"""Diagnose S4 -> S5 cross-level generalization and compare adaptation budgets."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

from thermal_gate.real_pipeline import load_scope

FEATURE_NAMES = ["power_max", "log_count", "log_total_power", "cx", "cy", "sx", "sy",
                 "conductivity", "ambient", "log_h", "rconv", "width", "height"]
MODEL_FILES = {
    "RFF": "thermal_gate/real_results/real_predictions.npz",
    "U-Net x3": "thermal_gate/model_comparison/unet_predictions.npz",
    "U-FNO": "thermal_gate/model_comparison/ufno_predictions.npz",
}


def case_masks(cases: np.ndarray):
    rank = np.zeros(len(cases), dtype=int)
    for case in np.unique(cases):
        idx = np.flatnonzero(cases == case)
        rank[idx] = np.arange(len(idx))
    return rank < 500, rank >= 500


def adaptation_curve(pred: np.ndarray, truth: np.ndarray, cases: np.ndarray,
                     pool: np.ndarray, holdout: np.ndarray) -> dict:
    result = {"zero_shot": float(np.abs(pred[holdout] - truth[holdout]).mean())}
    for shots in (10, 50, 100, 500):
        rng = np.random.default_rng(19)
        corrected = pred.copy()
        for case in np.unique(cases):
            pool_idx = np.flatnonzero(pool & (cases == case))
            query_idx = rng.choice(pool_idx, size=shots, replace=False)
            hold_idx = np.flatnonzero(holdout & (cases == case))
            model = LinearRegression().fit(
                pred[query_idx].ravel()[:, None], truth[query_idx].ravel())
            corrected[hold_idx] = model.predict(
                pred[hold_idx].reshape(-1, 1)).reshape(pred[hold_idx].shape)
        result[f"case_affine_k{shots}"] = float(
            np.abs(corrected[holdout] - truth[holdout]).mean())
    return result


def run(root: Path) -> dict:
    out = root / "thermal_gate/model_comparison"
    s4 = load_scope(root / "OpenTherm/datasets", "level4")
    s5 = load_scope(root / "OpenTherm/datasets", "level5")
    train_features = s4["features"][:10800]
    center = train_features.mean(axis=0)
    scale = train_features.std(axis=0) + 1e-6
    pool, holdout = case_masks(s5["case"])
    summary = {
        "feature_shift": {},
        "correlation_shift": {},
        "models": {},
        "adaptation": {},
    }
    for i, name in enumerate(FEATURE_NAMES):
        src, tgt = train_features[:, i], s5["features"][:, i]
        summary["feature_shift"][name] = {
            "source_mean": float(src.mean()), "source_std": float(src.std()),
            "target_mean": float(tgt.mean()), "target_std": float(tgt.std()),
            "standardized_shift": float((tgt.mean() - src.mean()) / (src.std() + 1e-9)),
        }
    src_corr = np.corrcoef(train_features.T)
    tgt_corr = np.corrcoef(s5["features"].T)
    pairs = []
    for i in range(len(FEATURE_NAMES)):
        for j in range(i + 1, len(FEATURE_NAMES)):
            pairs.append({
                "pair": f"{FEATURE_NAMES[i]}~{FEATURE_NAMES[j]}",
                "source": float(src_corr[i, j]), "target": float(tgt_corr[i, j]),
                "absolute_change": float(abs(src_corr[i, j] - tgt_corr[i, j])),
            })
    summary["correlation_shift"] = sorted(
        pairs, key=lambda item: item["absolute_change"], reverse=True)

    predictions = {}
    for name, relpath in MODEL_FILES.items():
        with np.load(root / relpath) as cache:
            pred = cache["s5_mean"]
        predictions[name] = pred
        error = pred - s5["truth"]
        mae = np.abs(error).mean(axis=(1, 2))
        ood = np.linalg.norm((s5["features"] - center) / scale, axis=1)
        model_result = {"per_case": {}, "risk_diagnostics": {
            "spearman_ood_mae": float(spearmanr(ood, mae).statistic),
            "spearman_power_mae": float(spearmanr(s5["features"][:, 0], mae).statistic),
        }}
        for case in np.unique(s5["case"]):
            idx = s5["case"] == case
            case_error = error[idx]
            bias = float(case_error.mean())
            variance = float(case_error.var())
            model_result["per_case"][str(case)] = {
                "mae": float(mae[idx].mean()),
                "rmse": float(np.sqrt((case_error ** 2).mean())),
                "bias": bias,
                "error_std": float(np.sqrt(variance)),
                "bias_squared_fraction": float(bias ** 2 / max(bias ** 2 + variance, 1e-12)),
                "ood_mean": float(ood[idx].mean()),
                "truth_rise_mean": float((s5["truth"][idx] - s5["truth"][idx].min(
                    axis=(1, 2))[:, None, None]).mean()),
            }
        summary["models"][name] = model_result
        summary["adaptation"][name] = adaptation_curve(
            pred, s5["truth"], s5["case"], pool, holdout)

    (out / "cross_level_diagnosis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    cases = list(np.unique(s5["case"]))
    x = np.arange(len(cases))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for offset, name in enumerate(MODEL_FILES):
        values = [summary["models"][name]["per_case"][case]["mae"] for case in cases]
        ax.bar(x + (offset - 1) * width, values, width=width, label=name)
    ax.set_xticks(x, cases)
    ax.set_ylabel("MAE (K)")
    ax.set_title("S5 per-package zero-shot error")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cross_level_case_mae.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for offset, name in enumerate(MODEL_FILES):
        fractions = [summary["models"][name]["per_case"][case]["bias_squared_fraction"]
                     for case in cases]
        ax.bar(x + (offset - 1) * width, fractions, width=width, label=name)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x, cases)
    ax.set_ylabel("Bias² / MSE")
    ax.set_title("Systematic bias dominates cross-level error")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cross_level_bias_variance.png", dpi=160)
    plt.close(fig)

    shifts = [summary["feature_shift"][name]["standardized_shift"] for name in FEATURE_NAMES]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(FEATURE_NAMES, shifts, color=["#dc2626" if v < 0 else "#2563eb" for v in shifts])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("(S5 mean - S4 mean) / S4 std")
    ax.set_title("Marginal feature shift")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cross_level_feature_shift.png", dpi=160)
    plt.close(fig)

    top_pairs = summary["correlation_shift"][:10]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(top_pairs))
    ax.scatter([p["source"] for p in top_pairs], y, label="S4", marker="o")
    ax.scatter([p["target"] for p in top_pairs], y, label="S5", marker="x")
    ax.set_yticks(y, [p["pair"] for p in top_pairs])
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Pearson correlation")
    ax.set_title("Largest source-target correlation changes")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cross_level_correlation_shift.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    budgets = [0, 10, 50, 100, 500]
    for name, curve in summary["adaptation"].items():
        values = [curve["zero_shot"], curve["case_affine_k10"], curve["case_affine_k50"],
                  curve["case_affine_k100"], curve["case_affine_k500"]]
        ax.plot(budgets, values, marker="o", label=name)
    ax.set_xlabel("Labeled samples per unseen package")
    ax.set_ylabel("Holdout MAE (K)")
    ax.set_title("Lightweight per-case affine calibration")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cross_level_adaptation_curve.png", dpi=160)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])
