"""ChipTherm pretraining and trust-gated selective-simulation pipeline."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from .chiptherm_model import ThermalUNet
from .core import temperature_metrics


def rasterize(row: dict) -> np.ndarray:
    width, height = float(row["package_width_mm"]), float(row["package_height_mm"])
    cell_w, cell_h = width / 64, height / 64
    layout = json.loads(row["layout_json"])["chiplets"]
    powers = json.loads(row["chiplet_power_W_json"])
    density = np.zeros((64, 64), dtype=np.float32)
    x_edges = np.arange(65) * cell_w
    y_edges = np.arange(65) * cell_h
    for chiplet in layout:
        x0 = float(chiplet["position"]["x"])
        y0 = float(chiplet["position"]["y"])
        w = float(chiplet["size"]["width"])
        h = float(chiplet["size"]["height"])
        power = float(powers[chiplet["name"]])
        overlap_x = np.maximum(0, np.minimum(x_edges[1:], x0 + w) - np.maximum(x_edges[:-1], x0))
        overlap_y = np.maximum(0, np.minimum(y_edges[1:], y0 + h) - np.maximum(y_edges[:-1], y0))
        density += (power / (w * h)) * np.outer(overlap_y, overlap_x) / (cell_w * cell_h)
    return density.astype(np.float32)


def load_chiptherm(root: Path) -> dict:
    files = sorted((root / "data").glob("samples-*.parquet"))
    table = pq.read_table(files)
    rows = table.to_pylist()
    densities, sizes, targets, features = [], [], [], []
    for row in rows:
        density = rasterize(row)
        size = np.array([row["package_width_mm"], row["package_height_mm"]], dtype=np.float32)
        target = np.asarray(row["temperature_K"], dtype=np.float32).reshape(64, 64)
        densities.append(density)
        sizes.append(size)
        targets.append(target)
        features.append([
            row["total_power_W"], size.prod(), row["chiplet_count"],
            row["active_chiplet_fraction"], row["dominant_chiplet_share"],
        ])
    return {
        "density": np.stack(densities)[:, None],
        "size": np.stack(sizes),
        "target": np.stack(targets)[:, None],
        "features": np.stack(features).astype(np.float32),
        "split": np.array([r["unseen_family_structural_generalization_split"] for r in rows]),
        "family": np.array([r["family_uid"] for r in rows]),
        "sample_id": np.array([r["sample_uid"] for r in rows]),
    }


def train_one(data: dict, seed: int, epochs: int, batch_size: int, output_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_idx = np.flatnonzero(data["split"] == "train")
    val_idx = np.flatnonzero(data["split"] == "val")
    model = ThermalUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    density = torch.from_numpy(data["density"])
    size = torch.from_numpy(data["size"])
    target = torch.from_numpy(data["target"])
    history = []
    best_val = float("inf")
    best_state = None
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(train_idx)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.from_numpy(order[start:start + batch_size])
            optimizer.zero_grad()
            pred = model(density[idx], size[idx])
            loss = loss_fn(pred, target[idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(idx)
        model.eval()
        val_losses = []
        with torch.inference_mode():
            for start in range(0, len(val_idx), batch_size):
                idx = torch.from_numpy(val_idx[start:start + batch_size])
                val_losses.append(float(loss_fn(model(density[idx], size[idx]), target[idx])) * len(idx))
        val_loss = sum(val_losses) / len(val_idx)
        history.append({"epoch": epoch, "train_mse": total_loss / len(train_idx), "val_mse": val_loss})
        print(f"seed={seed} epoch={epoch} train_mse={history[-1]['train_mse']:.4f} val_mse={val_loss:.4f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    path = output_dir / f"thermal_unet_seed{seed}.pt"
    torch.save({"model_state": model.state_dict(), "seed": seed, "best_val_mse": best_val,
                "architecture": "ThermalUNet", "input": "density,size", "output": "temperature_K"}, path)
    return {"seed": seed, "best_val_mse": best_val, "seconds": time.time() - started,
            "checkpoint": str(path), "history": history}


def predict_ensemble(data: dict, indices: np.ndarray, paths: list[Path], batch_size: int = 32):
    density = torch.from_numpy(data["density"])
    size = torch.from_numpy(data["size"])
    predictions = []
    for path in paths:
        model = ThermalUNet()
        model.load_state_dict(torch.load(path, map_location="cpu")["model_state"])
        model.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                idx = torch.from_numpy(indices[start:start + batch_size])
                outputs.append(model(density[idx], size[idx]).numpy())
        predictions.append(np.concatenate(outputs))
    stack = np.stack(predictions)
    return stack.mean(axis=0), stack.std(axis=0)


def standardize(values: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(values, [0.25, 0.75])
    return (values - np.median(values)) / (q75 - q25 + 1e-6)


def risk_score(mean: np.ndarray, std: np.ndarray, ood: np.ndarray, features: np.ndarray) -> np.ndarray:
    disagreement = standardize(std.mean(axis=(1, 2, 3)))
    distribution = standardize(ood)
    rise_per_power = (mean.mean(axis=(1, 2, 3)) - 298.15) / (features[:, 0] + 1e-6)
    physics = standardize(rise_per_power)
    return 0.45 * disagreement + 0.35 * distribution + 0.20 * physics


def choose_queries(scores: np.ndarray, families: np.ndarray, per_family: int, strategy: str,
                   seed: int = 19) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for family in np.unique(families):
        idx = np.flatnonzero(families == family)
        if strategy == "random":
            picked = rng.choice(idx, size=per_family, replace=False)
        else:
            picked = idx[np.argsort(-scores[idx])[:per_family]]
        selected.extend(picked.tolist())
    return np.array(sorted(selected), dtype=int)


def evaluate(mean: np.ndarray, target: np.ndarray, families: np.ndarray) -> dict:
    mean_fields, target_fields = mean[:, 0], target[:, 0]
    result = temperature_metrics(mean_fields, target_fields)
    result["per_family"] = {
        str(f): temperature_metrics(mean_fields[families == f], target_fields[families == f])
        for f in np.unique(families)
    }
    return result


def run_pipeline(root: Path, output_dir: Path, epochs: int = 8, seeds: list[int] | None = None,
                 batch_size: int = 32) -> dict:
    if seeds is None:
        seeds = [0, 1, 2]
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading ChipTherm...", flush=True)
    data = load_chiptherm(root)
    split_counts = {s: int((data["split"] == s).sum()) for s in ["train", "val", "test"]}
    print("split counts", split_counts, flush=True)
    training = [train_one(data, seed, epochs, batch_size, output_dir) for seed in seeds]
    paths = [Path(item["checkpoint"]) for item in training]
    val_idx = np.flatnonzero(data["split"] == "val")
    test_idx = np.flatnonzero(data["split"] == "test")
    print("Ensemble inference...", flush=True)
    val_mean, val_std = predict_ensemble(data, val_idx, paths, batch_size)
    test_mean, test_std = predict_ensemble(data, test_idx, paths, batch_size)

    train_features = data["features"][data["split"] == "train"]
    center, scale = train_features.mean(axis=0), train_features.std(axis=0) + 1e-6
    val_ood = np.linalg.norm((data["features"][val_idx] - center) / scale, axis=1)
    test_ood = np.linalg.norm((data["features"][test_idx] - center) / scale, axis=1)
    val_risk = risk_score(val_mean, val_std, val_ood, data["features"][val_idx])
    test_risk = risk_score(test_mean, test_std, test_ood, data["features"][test_idx])
    threshold = float(np.quantile(val_risk, 0.50))
    accepted = test_risk <= threshold
    test_mae = np.abs(test_mean - data["target"][test_idx]).mean(axis=(1, 2, 3))

    families = data["family"][test_idx]
    rank = np.zeros(len(families), dtype=int)
    for family in np.unique(families):
        idx = np.flatnonzero(families == family)
        rank[idx] = np.arange(len(idx))
    pool_mask, holdout_mask = rank < 100, rank >= 100
    baseline = evaluate(test_mean[holdout_mask], data["target"][test_idx][holdout_mask], families[holdout_mask])
    experiments = {}
    for strategy in ("random", "risk"):
        pool_idx = np.flatnonzero(pool_mask)
        local_query = choose_queries(test_risk[pool_mask], families[pool_mask], 20, strategy)
        query_idx = pool_idx[local_query]
        for feedback in ("none", "mean"):
            corrected = test_mean.copy()
            if feedback == "mean":
                for family in np.unique(families):
                    fi = np.flatnonzero(families == family)
                    qi = np.intersect1d(fi, query_idx)
                    hi = fi[rank[fi] >= 100]
                    residual = (data["target"][test_idx][qi] - test_mean[qi]).mean(axis=(1, 2, 3))
                    corrected[hi] += float(residual.mean())
            experiments[f"{strategy}_{feedback}"] = {
                "query_indices": query_idx.tolist(),
                "metrics": evaluate(corrected[holdout_mask], data["target"][test_idx][holdout_mask],
                                    families[holdout_mask]),
            }

    report = {
        "provenance": "ChipTherm real HotSpot labels; ThermalU-Net trained from scratch on 40 families",
        "dataset": {"samples": len(data["split"]), "families": len(np.unique(data["family"])),
                    "split": split_counts, "protocol": "unseen_family_structural_generalization"},
        "model": {"architecture": "ThermalUNet", "parameters": sum(p.numel() for p in ThermalUNet().parameters()),
                  "seeds": seeds, "epochs": epochs, "batch_size": batch_size},
        "training": training,
        "test": evaluate(test_mean, data["target"][test_idx], families),
        "holdout_baseline": baseline,
        "gate": {"threshold": threshold, "accept_rate": float(accepted.mean()),
                 "accepted_mae": float(test_mae[accepted].mean()),
                 "violation_rate_5K": float((test_mae[accepted] > 5).mean())},
        "experiments": experiments,
    }
    np.savez_compressed(output_dir / "chiptherm_predictions.npz", mean=test_mean, std=test_std,
                        risk=test_risk, ood=test_ood, family=families.astype(str),
                        sample_id=data["sample_id"][test_idx].astype(str), target=data["target"][test_idx])
    (output_dir / "chiptherm_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plots(output_dir, data["target"][test_idx], test_mean, families, test_risk, test_mae, training)
    write_markdown(output_dir, report)
    return report


def make_plots(output_dir: Path, target: np.ndarray, mean: np.ndarray, families: np.ndarray,
               risk: np.ndarray, mae: np.ndarray, training: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for item in training:
        ax.plot([h["epoch"] for h in item["history"]], [h["val_mse"] for h in item["history"]],
                label=f"seed {item['seed']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE")
    ax.set_title("ChipTherm ThermalU-Net training")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(np.unique(families))
    ax.bar(names, [mae[families == f].mean() for f in names], color="#42d6c7")
    ax.set_ylabel("MAE (K)")
    ax.set_title("ChipTherm unseen-family MAE")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "per_family_mae.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(risk, mae, s=5, alpha=0.3)
    ax.set_xlabel("Fused risk")
    ax.set_ylabel("MAE (K)")
    ax.set_title("ChipTherm risk versus error")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "risk_vs_error.png", dpi=150)
    plt.close(fig)

    idx = np.argsort(-mae)[:3]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for row, i in enumerate(idx):
        for col, (field, title) in enumerate([(target[i, 0], "Ground truth"), (mean[i, 0], "Prediction"),
                                              (np.abs(mean[i, 0] - target[i, 0]), "Absolute error")]):
            ax = axes[row, col]
            im = ax.imshow(field, cmap="inferno")
            ax.set_title(f"{families[i]} · {title}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Three highest-MAE unseen-family samples")
    fig.tight_layout()
    fig.savefig(output_dir / "worst_cases.png", dpi=140)
    plt.close(fig)


def write_markdown(output_dir: Path, report: dict) -> None:
    test = report["test"]
    lines = [
        "# ChipTherm 预训练与可信度闭环报告", "",
        "> 数据：ChipTherm HotSpot 10,000 样本",
        "> 协议：unseen-family structural generalization，40/5/5 家族划分",
        "> 模型：从零训练的 ThermalU-Net 三种子集成", "",
        "## 1. 数据与模型", "",
        f"- 样本数：{report['dataset']['samples']}",
        f"- 家族数：{report['dataset']['families']}",
        f"- 划分：{report['dataset']['split']}",
        f"- 参数量：{report['model']['parameters']:,}",
        f"- 种子：{report['model']['seeds']}",
        f"- 每模型训练轮数：{report['model']['epochs']}", "",
        "## 2. 未见家族测试结果", "",
        f"- MAE：{test['MAE']:.3f} K",
        f"- RMSE：{test['RMSE']:.3f} K",
        f"- MaxAE：{test['MaxAE']:.3f} K",
        f"- ETmax：{test['ETmax']:.3f} K",
        f"- Top50：{test['Top50']:.3f} K", "",
        "## 3. 门控与选择性仿真", "",
        f"- 门控阈值：{report['gate']['threshold']:.4f}",
        f"- 测试接受率：{report['gate']['accept_rate']:.1%}",
        f"- 接受样本 MAE：{report['gate']['accepted_mae']:.3f} K",
        f"- 接受样本 >5K 越限率：{report['gate']['violation_rate_5K']:.1%}", "",
        "| 实验 | MAE | Top50 | ETmax |", "|---|---:|---:|---:|",
    ]
    for name, item in report["experiments"].items():
        m = item["metrics"]
        lines.append(f"| {name} | {m['MAE']:.3f} | {m['Top50']:.3f} | {m['ETmax']:.3f} |")
    lines += ["", "## 4. 结论", "",
              "1. ChipTherm 可在国内镜像直接下载并用于真实训练。",
              "2. ThermalU-Net 参数量小，CPU 可完成训练和推理。",
              "3. 三种子集成可用于估计模型分歧。",
              "4. 门控与选择性仿真闭环已跑通。",
              "5. ChipTherm 使用固定热配置，不能替代 OpenTherm 的材料/冷却泛化实验。", ""]
    (output_dir / "chiptherm_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=root / "ChipTherm")
    parser.add_argument("--output-dir", type=Path, default=root / "thermal_gate" / "chiptherm_results")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_pipeline(args.data_root, args.output_dir, args.epochs, args.seeds, args.batch_size)


if __name__ == "__main__":
    main()
