"""Build and evaluate a label-free ThermalGate for the S1 3D U-Net."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from train_s1_3dunet import S1Dataset, UNet3D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def extract_features(dataset, max_samples=None, seed=0):
    n = len(dataset)
    indices = np.arange(n)
    if max_samples and max_samples < n:
        indices = np.sort(np.random.default_rng(seed).choice(n, max_samples, replace=False))
    rows, cases = [], []
    for i in indices:
        x, _ = dataset[int(i)]
        power = x[0].numpy()
        mask = x[4].numpy() > 0
        valid = power[mask]
        total = float(valid.sum())
        mx = float(valid.max())
        mean = float(valid.mean())
        std = float(valid.std())
        p95 = float(np.quantile(valid, 0.95))
        top1 = float(np.sort(valid.ravel())[-max(1, valid.size // 100):].mean())
        conc = mx / max(total, 1e-6)
        frac2 = float((valid > 2 * mean).mean())
        pooled = []
        for layer in range(4):
            if mask[layer].any():
                p = power[layer].reshape(4, 16, 4, 16).mean(axis=(1, 3)).ravel()
            else:
                p = np.zeros(16)
            pooled.extend(p.tolist())
        case_onehot = x[5:, 0, 0, 0].numpy()
        row = np.array([total, mx, mean, std, p95, top1, conc, frac2, float(mask.sum())] + pooled + case_onehot.tolist(), dtype=np.float32)
        rows.append(row)
        cases.append(dataset.records[int(i)][0])
        del x
    return np.stack(rows), np.array(cases)


def fit_ood(train_features):
    scaler = StandardScaler().fit(train_features)
    z = scaler.transform(train_features)
    pca = PCA(n_components=min(12, z.shape[1]), random_state=0).fit(z)
    p = pca.transform(z)
    mean = p.mean(0)
    cov = np.cov(p.T) + np.eye(p.shape[1]) * 1e-3
    inv = np.linalg.inv(cov)
    return scaler, pca, mean, inv


def ood_distance(features, ood):
    scaler, pca, mean, inv = ood
    p = pca.transform(scaler.transform(features))
    d = p - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


def predict_tta(model, dataset, device, batch_size, stats):
    device = torch.device(device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, stds = [], []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            variants = []
            for scale in (1.0, 1.05):
                xv = xb.clone()
                xv[:, 0] *= scale
                xv = xv.to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(xv)
                variants.append(out.float().cpu().numpy()[:, 0])
            v = np.stack(variants)
            preds.append(v[0])
            stds.append(v.std(axis=0))
    pred = np.concatenate(preds) * stats["temperature_std"] + stats["temperature_mean"]
    std = np.concatenate(stds) * stats["temperature_std"]
    return pred, std


def truth_array(dataset, stats):
    vals = []
    for _, y in dataset:
        vals.append(y.numpy()[0])
    return np.array(vals) * stats["temperature_std"] + stats["temperature_mean"]


def mask_array(dataset):
    vals = []
    for x, _ in dataset:
        vals.append(x[4].numpy())
    return np.array(vals)


def sample_metrics(pred, truth, mask):
    out = {k: [] for k in ("mae", "rmse", "maxae", "etmax", "top50")}
    for p, t, m in zip(pred, truth, mask):
        valid = m > 0
        pv, tv = p[valid], t[valid]
        e = pv - tv
        out["mae"].append(np.abs(e).mean())
        out["rmse"].append(np.sqrt((e ** 2).mean()))
        out["maxae"].append(np.abs(e).max())
        out["etmax"].append(abs(pv.max() - tv.max()))
        idx = np.argpartition(tv, -min(50, tv.size))[-min(50, tv.size):]
        out["top50"].append(np.abs(pv[idx] - tv[idx]).mean())
    return {k: np.array(v) for k, v in out.items()}


def aggregate(metrics, idx=None):
    if idx is None:
        idx = np.ones(len(metrics["mae"]), dtype=bool)
    return {
        "MAE": float(metrics["mae"][idx].mean()),
        "RMSE": float(metrics["rmse"][idx].mean()),
        "MaxAE": float(metrics["maxae"][idx].max()),
        "ETmax": float(metrics["etmax"][idx].mean()),
        "Top50": float(metrics["top50"][idx].mean()),
        "P95_MAE": float(np.quantile(metrics["mae"][idx], 0.95)),
        "n": int(idx.sum()),
    }


def zscore(x, ref):
    iqr = np.quantile(ref, 0.75) - np.quantile(ref, 0.25) + 1e-6
    return (x - np.median(ref)) / iqr


def build_risk(ood_v, std_v, pred_v, feat_v, reference):
    std_mean = std_v.reshape(std_v.shape[0], -1).mean(1)
    pred_max = pred_v.reshape(pred_v.shape[0], -1).max(1)
    conc = feat_v[:, 6]
    risk = (zscore(ood_v, reference["ood"]) + zscore(std_mean, reference["std"])
            + 0.5 * zscore(pred_max, reference["pred_max"]) + 0.5 * zscore(conc, reference["conc"]))
    return risk


def violation(metrics, mae_threshold=1.0, etmax_threshold=1.0):
    return (metrics["mae"] > mae_threshold) | (metrics["etmax"] > etmax_threshold)


def run(args):
    root = args.data_root.resolve()
    meta = json.loads((root / "dataset_meta.json").read_text())
    stats = meta["global_stats"]
    cases = list(meta["cases"])
    datasets = {
        "train": S1Dataset(root, cases, "train", 64, 4, True, "case"),
        "val": S1Dataset(root, cases, "val", 64, 4, True, "case"),
        "test": S1Dataset(root, cases, "test", 64, 4, True, "case"),
    }
    model = UNet3D(in_channels=13, base_channels=16)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.to(args.device).eval()

    train_feats, _ = extract_features(datasets["train"], args.ood_train_samples, args.seed)
    val_feats, _ = extract_features(datasets["val"])
    test_feats, test_cases = extract_features(datasets["test"])
    ood = fit_ood(train_feats)
    ood_val, ood_test = ood_distance(val_feats, ood), ood_distance(test_feats, ood)

    pred_val, std_val = predict_tta(model, datasets["val"], args.device, args.batch_size, stats)
    pred_test, std_test = predict_tta(model, datasets["test"], args.device, args.batch_size, stats)
    truth_val = truth_array(datasets["val"], stats)
    truth_test = truth_array(datasets["test"], stats)
    mask_val = mask_array(datasets["val"])
    mask_test = mask_array(datasets["test"])

    reference = {
        "ood": ood_val,
        "std": std_val.reshape(std_val.shape[0], -1).mean(1),
        "pred_max": pred_val.reshape(pred_val.shape[0], -1).max(1),
        "conc": val_feats[:, 6],
    }
    risk_val = build_risk(ood_val, std_val, pred_val, val_feats, reference)
    risk_test = build_risk(ood_test, std_test, pred_test, test_feats, reference)
    m_val, m_test = sample_metrics(pred_val, truth_val, mask_val), sample_metrics(pred_test, truth_test, mask_test)
    v_val, v_test = violation(m_val), violation(m_test)

    results = {"checkpoint": str(args.checkpoint), "test_all": aggregate(m_test),
               "test_violation_rate": float(v_test.mean()), "gates": {}, "selective_simulation": {}, "per_case": {}}
    order = np.argsort(risk_val)
    cum_viol = np.cumsum(v_val[order]) / np.arange(1, len(v_val) + 1)
    valid = np.where(cum_viol <= args.max_violation)[0]
    chosen = int(valid[-1]) + 1 if len(valid) else 1
    calibrated_threshold = float(np.sort(risk_val)[chosen - 1])
    thresholds = [("target_violation", calibrated_threshold)]
    for q in (0.9, 0.7, 0.5):
        thresholds.append((f"accept_{int(q*100)}", float(np.quantile(risk_val, q))))
    for name, threshold in thresholds:
        accepted = risk_test <= threshold
        results["gates"][name] = {
            "threshold": threshold,
            "accept_rate": float(accepted.mean()),
            "simulation_saving_rate": float(1 - accepted.mean()),
            "accepted_metrics": aggregate(m_test, accepted),
            "accepted_violation_rate": float(v_test[accepted].mean()) if accepted.any() else None,
        }

    rng = np.random.default_rng(args.seed)
    for budget in (0.01, 0.05, 0.10):
        n = max(1, int(len(test_cases) * budget))
        risk_idx = np.argsort(-risk_test)[:n]
        random_idx = rng.choice(len(test_cases), n, replace=False)
        mixed_idx = np.unique(np.r_[risk_idx[: n // 2], random_idx[: n - n // 2]])
        for strategy, idx in (("random", random_idx), ("risk", risk_idx), ("mixed", mixed_idx)):
            residual = truth_test[idx] - pred_test[idx]
            pooled = np.full_like(pred_test, np.nan)
            for i, j in enumerate(idx):
                layer_valid = mask_test[j] > 0
                pooled[j][layer_valid] = residual[i][layer_valid]
            median_field = np.nanmedian(pooled[idx], axis=0)
            median_field = np.nan_to_num(median_field)
            corrected = pred_test + median_field * (mask_test > 0)
            m_corrected = sample_metrics(corrected, truth_test, mask_test)
            results["selective_simulation"][f"{strategy}_{int(budget*100)}pct"] = {
                "query_count": int(len(idx)),
                "before_MSE": aggregate(m_test)["MAE"],
                "after_MSE": aggregate(m_corrected)["MAE"],
                "after_ETmax": aggregate(m_corrected)["ETmax"],
                "after_Top50": aggregate(m_corrected)["Top50"],
            }
    for case in cases:
        idx = test_cases == case
        if idx.any():
            results["per_case"][case] = aggregate(m_test, idx)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "thermalgate_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(risk_test, m_test["mae"], s=8, alpha=0.25)
    ax.set_xlabel("Risk score"); ax.set_ylabel("Sample MAE (K)"); ax.set_title("Risk vs error on S1 test")
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / "risk_vs_error.png", dpi=170); plt.close(fig)

    names = list(results["gates"])
    rates = [results["gates"][n]["accept_rate"] for n in names]
    viols = [results["gates"][n]["accepted_violation_rate"] or 0 for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(x - .18, rates, .36, label="Accept rate", color="#00A896")
    ax.bar(x + .18, viols, .36, label="Accepted violation rate", color="#D1495B")
    ax.set_xticks(x, names, rotation=15, ha="right"); ax.legend(); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(out / "gate_comparison.png", dpi=170); plt.close(fig)

    keys = list(results["selective_simulation"])
    before = [results["selective_simulation"][k]["before_MSE"] for k in keys]
    after = [results["selective_simulation"][k]["after_MSE"] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(keys))
    ax.bar(x - .18, before, .36, label="Before feedback", color="#5B6B7A")
    ax.bar(x + .18, after, .36, label="After feedback", color="#F4A261")
    ax.set_xticks(x, keys, rotation=25, ha="right"); ax.set_ylabel("MAE (K)")
    ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(out / "feedback_comparison.png", dpi=170); plt.close(fig)

    lines = ["# S1 3D ThermalGate 评测结果", "",
             f"主模型：`{args.checkpoint}`", "",
             "## Test all", "", f"- MAE: {results['test_all']['MAE']:.4f} K",
             f"- ETmax: {results['test_all']['ETmax']:.4f} K", f"- Top50: {results['test_all']['Top50']:.4f} K",
             f"- 越限率: {results['test_violation_rate']:.4f}", "", "## Gates", "",
             "| Gate | Accept | Accepted MAE | Accepted violation | Saving |", "|---|---:|---:|---:|---:|"]
    for name, g in results["gates"].items():
        lines.append(f"| {name} | {g['accept_rate']:.3f} | {g['accepted_metrics']['MAE']:.4f} | "
                     f"{g['accepted_violation_rate']:.3f} | {g['simulation_saving_rate']:.3f} |")
    lines += ["", "## Selective simulation + feedback", "",
              "| Strategy | Query | MAE before | MAE after |", "|---|---:|---:|---:|"]
    for name, g in results["selective_simulation"].items():
        lines.append(f"| {name} | {g['query_count']} | {g['before_MSE']:.4f} | {g['after_MSE']:.4f} |")
    (out / "thermalgate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-violation", type=float, default=0.10)
    p.add_argument("--ood-train-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
