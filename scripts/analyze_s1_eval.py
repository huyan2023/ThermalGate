"""Detailed S1 test error analysis for the 3D U-Net baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_s1_3dunet import S1Dataset, UNet3D


def sample_metrics(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict:
    mae, rmse, maxae, etmax, top50 = [], [], [], [], []
    for p, t, m in zip(pred, truth, mask):
        valid = m > 0
        pv, tv = p[valid], t[valid]
        error = pv - tv
        mae.append(np.abs(error).mean())
        rmse.append(np.sqrt((error ** 2).mean()))
        maxae.append(np.abs(error).max())
        etmax.append(abs(pv.max() - tv.max()))
        idx = np.argpartition(tv, -min(50, tv.size))[-min(50, tv.size):]
        top50.append(np.abs(pv[idx] - tv[idx]).mean())
    return {"mae": np.array(mae), "rmse": np.array(rmse), "maxae": np.array(maxae),
            "etmax": np.array(etmax), "top50": np.array(top50)}


def run(args):
    root = args.data_root.resolve()
    meta = json.loads((root / "dataset_meta.json").read_text())
    cases = list(meta["cases"])
    dataset = S1Dataset(root, cases, "test", 64, 4, True, "case")
    device = torch.device(args.device)
    model = UNet3D(in_channels=13, base_channels=16)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.to(device).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    preds, targets, masks = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            masks.append(xb[:, 4].numpy())
            xb = xb.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(xb)
            preds.append(out.float().cpu().numpy()[:, 0])
            targets.append(yb.float().cpu().numpy()[:, 0])
    pred = np.concatenate(preds).astype(np.float16)
    truth = np.concatenate(targets).astype(np.float16)
    mask = np.concatenate(masks)
    stats = meta["global_stats"]
    pred_k = pred.astype(np.float32) * stats["temperature_std"] + stats["temperature_mean"]
    truth_k = truth.astype(np.float32) * stats["temperature_std"] + stats["temperature_mean"]
    metrics = sample_metrics(pred_k, truth_k, mask)
    case_names = np.array([dataset.records[i][0] for i in range(len(dataset))])
    sample_indices = np.array([dataset.records[i][1] for i in range(len(dataset))])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "s1_eval_per_sample.npz",
                        case=case_names, sample_index=sample_indices, **metrics)
    worst = np.argsort(-metrics["maxae"])[:30]
    np.savez_compressed(args.output / "s1_eval_worst_cases.npz",
                        indices=worst, case=case_names[worst], sample_index=sample_indices[worst],
                        pred=pred_k[worst], truth=truth_k[worst], mask=mask[worst],
                        **{k: v[worst] for k, v in metrics.items()})
    summary = {"overall": {k: {"mean": float(v.mean()), "p50": float(np.quantile(v, .5)),
                               "p95": float(np.quantile(v, .95)), "p99": float(np.quantile(v, .99)),
                               "max": float(v.max())} for k, v in metrics.items()},
               "outlier_counts": {f"maxae_{thr}K": int((metrics["maxae"] > thr).sum()) for thr in (1, 2, 5, 10)},
               "per_case": {}, "worst": []}
    for case in cases:
        idx = case_names == case
        summary["per_case"][case] = {k: {"mean": float(v[idx].mean()), "p95": float(np.quantile(v[idx], .95)),
                                        "max": float(v[idx].max())} for k, v in metrics.items()}
    for i in worst[:20]:
        summary["worst"].append({"case": str(case_names[i]), "sample_index": int(sample_indices[i]),
                                 **{k: float(v[i]) for k, v in metrics.items()}})
    (args.output / "s1_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(metrics["mae"], bins=80, color="#00A896", alpha=.8)
    axes[0].set_xlabel("MAE (K)"); axes[0].set_ylabel("Count"); axes[0].set_title("S1 test MAE distribution")
    axes[1].hist(metrics["maxae"], bins=80, color="#D1495B", alpha=.8)
    axes[1].set_xlabel("MaxAE (K)"); axes[1].set_ylabel("Count"); axes[1].set_title("S1 test MaxAE distribution")
    fig.tight_layout(); fig.savefig(args.output / "s1_eval_error_distribution.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(cases))
    ax.bar(x - .18, [summary["per_case"][c]["mae"]["mean"] for c in cases], .36, label="MAE", color="#00A896")
    ax.bar(x + .18, [summary["per_case"][c]["etmax"]["mean"] for c in cases], .36, label="ETmax", color="#F4A261")
    ax.set_xticks(x, cases, rotation=20, ha="right"); ax.set_ylabel("Error (K)"); ax.set_title("S1 per-case error")
    ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout(); fig.savefig(args.output / "s1_eval_per_case.png", dpi=170); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, i in zip(axes.ravel(), worst[:8]):
        err = np.abs(pred_k[i] - truth_k[i])
        err[mask[i] <= 0] = 0
        err = err.max(axis=0)
        im = ax.imshow(err, cmap="inferno", vmin=0, vmax=max(float(err.max()), 1))
        ax.set_title(f"{case_names[i]} #{sample_indices[i]}\nMaxAE {metrics['maxae'][i]:.2f} K", fontsize=10)
        ax.axis("off"); fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout(); fig.savefig(args.output / "s1_eval_worst_heatmaps.png", dpi=170); plt.close(fig)
    print(json.dumps(summary["overall"], indent=2), flush=True)
    print(json.dumps(summary["outlier_counts"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    run(parser.parse_args())
