"""Real OpenTherm S4/S5 lightweight surrogate and selective-simulation pipeline.

This is a fallback baseline when official U-FNO checkpoints cannot be downloaded.
It does not reproduce the U-FNO reference numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

import h5py
import numpy as np

from .core import temperature_metrics


def pool_grid(field: np.ndarray, grid: int = 8) -> np.ndarray:
    if field.shape[-2] % grid or field.shape[-1] % grid:
        raise ValueError("field dimensions must be divisible by grid")
    factor_h, factor_w = field.shape[-2] // grid, field.shape[-1] // grid
    return field.reshape(*field.shape[:-2], grid, factor_h, grid, factor_w).mean(axis=(-3, -1))


def expand_grid(field: np.ndarray, size: int = 64) -> np.ndarray:
    factor = size // field.shape[-1]
    return np.repeat(np.repeat(field, factor, axis=-2), factor, axis=-1)


def extract_features(inputs: np.ndarray) -> np.ndarray:
    """inputs: (B,Y,X,P), channels follow OpenTherm S4/S5 schema."""
    power = inputs[:, :, :, 0]
    occupied = power > 0
    count = occupied.sum(axis=(1, 2)).astype(np.float32) + 1.0
    yy, xx = np.mgrid[0:inputs.shape[1], 0:inputs.shape[2]]
    weight = power * occupied
    total = weight.sum(axis=(1, 2)) + 1e-6
    cx = (weight * xx).sum(axis=(1, 2)) / total
    cy = (weight * yy).sum(axis=(1, 2)) / total
    sx = np.sqrt((weight * (xx - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / total)
    sy = np.sqrt((weight * (yy - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / total)
    ambient = inputs[:, :, :, 4].mean(axis=(1, 2))
    h = inputs[:, :, :, 5].mean(axis=(1, 2))
    rconv = inputs[:, :, :, 6].mean(axis=(1, 2))
    conductivity = inputs[:, :, :, 3].mean(axis=(1, 2))
    return np.stack([
        power.max(axis=(1, 2)), np.log1p(count), np.log1p(total),
        cx, cy, sx, sy, conductivity, ambient, np.log(np.maximum(h, 1e-6)), rconv,
        inputs[:, :, :, 1].mean(axis=(1, 2)), inputs[:, :, :, 2].mean(axis=(1, 2)),
    ], axis=1).astype(np.float32)


def load_scope(root: Path, level: str, chunk_size: int = 500) -> dict:
    folder = root / f"{level}_steady"
    features, targets = [], []
    with h5py.File(folder / "input.mat", "r") as fi, h5py.File(folder / "output.mat", "r") as fo:
        x = fi["data"]
        y = fo["data"]
        if x.ndim != 5 or y.ndim != 4:
            raise ValueError(f"Unexpected MAT shapes: {x.shape}, {y.shape}")
        for start in range(0, x.shape[0], chunk_size):
            stop = min(start + chunk_size, x.shape[0])
            xb = np.asarray(x[start:stop], dtype=np.float32)
            yb = np.asarray(y[start:stop], dtype=np.float32)
            xb = xb.transpose(0, 3, 4, 1, 2)[:, :, :, :, 0]
            yb = yb[:, 0]
            features.append(extract_features(xb))
            targets.append(yb)
    result = {
        "features": np.concatenate(features),
        "truth": np.concatenate(targets),
        "sample_id": np.array([f"{level}-{i}" for i in range(x.shape[0])]),
    }
    manifest = folder / "manifest.json"
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = records.get("samples", records.get("records", []))
        result["case"] = np.array([str(r.get("case", r.get("case_id", "unknown"))) for r in records])
    else:
        result["case"] = np.array([f"case-{i % 10 + 1}" for i in range(len(result["sample_id"]))])
    return result


class RealRFFEnsemble:
    def __init__(self, n_features: int = 256, ensemble_size: int = 3, seed: int = 11):
        self.n_features = n_features
        self.ensemble_size = ensemble_size
        self.seed = seed
        self.models = []

    def fit(self, features: np.ndarray, truth: np.ndarray) -> "RealRFFEnsemble":
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0) + 1e-6
        self.center = self.mean.copy()
        z = (features - self.mean) / self.scale
        target = pool_grid(truth).reshape(len(truth), -1).astype(np.float64)
        self.target_mean = float(target.mean())
        target -= self.target_mean
        rng = np.random.default_rng(self.seed)
        self.models = []
        for _ in range(self.ensemble_size):
            w = rng.normal(size=(features.shape[1], self.n_features)) / np.sqrt(features.shape[1])
            b = rng.uniform(0, 2 * np.pi, size=self.n_features)
            phi = np.concatenate([np.cos(z @ w + b), np.sin(z @ w + b), np.ones((len(z), 1))], axis=1)
            coef = np.linalg.solve(phi.T @ phi + 3.0 * np.eye(phi.shape[1]), phi.T @ target)
            self.models.append((w, b, coef))
        return self

    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = (features - self.mean) / self.scale
        outputs = []
        for w, b, coef in self.models:
            phi = np.concatenate([np.cos(z @ w + b), np.sin(z @ w + b), np.ones((len(z), 1))], axis=1)
            outputs.append(expand_grid((phi @ coef).reshape(-1, 8, 8) + self.target_mean))
        stack = np.stack(outputs)
        ood = np.linalg.norm(z, axis=1)
        return stack.mean(axis=0), stack.std(axis=0), ood


def standardize(values: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(values, [0.25, 0.75])
    return (values - np.median(values)) / (q75 - q25 + 1e-6)


def risk_score(mean: np.ndarray, std: np.ndarray, ood: np.ndarray, features: np.ndarray) -> np.ndarray:
    disagreement = standardize(std.mean(axis=(1, 2)))
    distribution = standardize(ood)
    power = features[:, 2] + 1e-6
    rise_per_power = (mean.mean(axis=(1, 2)) - features[:, 8]) / power
    physics = standardize(rise_per_power)
    return 0.45 * disagreement + 0.35 * distribution + 0.20 * physics


def choose_queries(scores: np.ndarray, cases: np.ndarray, per_case: int, strategy: str,
                   seed: int = 19) -> np.ndarray:
    selected = []
    rng = np.random.default_rng(seed)
    for case in np.unique(cases):
        idx = np.flatnonzero(cases == case)
        if strategy == "random":
            picked = rng.choice(idx, size=min(per_case, len(idx)), replace=False)
        elif strategy == "risk":
            picked = idx[np.argsort(-scores[idx], kind="stable")[:per_case]]
        else:
            raise ValueError(strategy)
        selected.extend(picked.tolist())
    return np.array(sorted(selected), dtype=int)


def evaluate_groups(mean: np.ndarray, truth: np.ndarray, cases: np.ndarray) -> dict:
    overall = temperature_metrics(mean, truth)
    overall["per_case"] = {str(case): temperature_metrics(mean[cases == case], truth[cases == case])
                           for case in np.unique(cases)}
    return overall


def run_pipeline(data_root: Path, output_dir: Path, n_features: int = 256) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading S4/S5 MAT files...", flush=True)
    s4 = load_scope(data_root, "level4")
    s5 = load_scope(data_root, "level5")
    train = slice(0, 10800)
    calibration = slice(10800, 12000)
    source_test = slice(12000, 15000)
    print("Training lightweight RFF ensemble on real S4 data...", flush=True)
    model = RealRFFEnsemble(n_features=n_features).fit(s4["features"][train], s4["truth"][train])

    print("Predicting S4 calibration/test and S5...", flush=True)
    cal_mean, cal_std, cal_ood = model.predict(s4["features"][calibration])
    src_mean, src_std, src_ood = model.predict(s4["features"][source_test])
    s5_mean, s5_std, s5_ood = model.predict(s5["features"])
    source_metrics = evaluate_groups(src_mean, s4["truth"][source_test], s4["case"][source_test])
    zero_shot_metrics = evaluate_groups(s5_mean, s5["truth"], s5["case"])

    cal_scores = risk_score(cal_mean, cal_std, cal_ood, s4["features"][calibration])
    threshold = float(np.quantile(cal_scores, 0.50))
    pool_scores = risk_score(s5_mean, s5_std, s5_ood, s5["features"])
    case_rank = np.zeros(len(s5["case"]), dtype=int)
    for case in np.unique(s5["case"]):
        idx = np.flatnonzero(s5["case"] == case)
        case_rank[idx] = np.arange(len(idx))
    pool_mask = case_rank < 500
    holdout_mask = ~pool_mask
    accepted = pool_scores <= threshold
    cal_mae = np.abs(cal_mean - s4["truth"][calibration]).mean(axis=(1, 2))
    holdout_baseline = evaluate_groups(s5_mean[holdout_mask], s5["truth"][holdout_mask], s5["case"][holdout_mask])

    report = {
        "provenance": "Real OpenTherm S4/S5 labels; lightweight RFF surrogate, not official U-FNO",
        "model": {"type": "RFF-Ridge ensemble", "n_features": n_features, "ensemble_size": 3},
        "split": {"s4_train": 10800, "s4_calibration": 1200, "s4_test": 3000, "s5_total": 5000,
                  "s5_query_pool": int(pool_mask.sum()), "s5_holdout": int(holdout_mask.sum())},
        "source_test": source_metrics,
        "s5_zero_shot": zero_shot_metrics,
        "s5_holdout_baseline": holdout_baseline,
        "gate": {"threshold": threshold, "s5_accept_rate": float(accepted.mean()),
                 "s5_holdout_accept_rate": float(accepted[holdout_mask].mean()),
                 "calibration_accepted_MAE": float(cal_mae[cal_scores <= threshold].mean())},
        "experiments": {},
    }

    for strategy in ("random", "risk"):
        pool_idx = np.flatnonzero(pool_mask)
        local_query = choose_queries(pool_scores[pool_mask], s5["case"][pool_mask],
                                     per_case=50, strategy=strategy)
        query_idx = pool_idx[local_query]
        for feedback in ("none", "mean", "median"):
            corrected = s5_mean.copy()
            if feedback != "none":
                for case in np.unique(s5["case"]):
                    case_idx = np.flatnonzero(s5["case"] == case)
                    queried_case = np.intersect1d(case_idx, query_idx)
                    holdout_case = case_idx[case_rank[case_idx] >= 500]
                    residual = (s5["truth"][queried_case] - s5_mean[queried_case]).mean(axis=(1, 2))
                    offset = float(residual.mean() if feedback == "mean" else np.median(residual))
                    corrected[holdout_case] += offset
            key = f"{strategy}_{feedback}"
            report["experiments"][key] = {
                "strategy": strategy,
                "feedback": feedback,
                "query_count": int(len(query_idx)),
                "query_indices": query_idx.tolist(),
                "metrics": evaluate_groups(
                    corrected[holdout_mask], s5["truth"][holdout_mask], s5["case"][holdout_mask]),
            }
            print(key, {k: v for k, v in report["experiments"][key]["metrics"].items() if k != "per_case"}, flush=True)

    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    s5_mae = np.abs(s5_mean - s5["truth"]).mean(axis=(1, 2))
    report["risk_diagnostics"] = {
        "spearman_risk_mae": float(spearmanr(pool_scores, s5_mae).statistic),
        "spearman_ood_mae": float(spearmanr(s5_ood, s5_mae).statistic),
        "spearman_disagreement_mae": float(spearmanr(s5_std.mean(axis=(1, 2)), s5_mae).statistic),
        "auc_risk_mae_gt_10K": float(roc_auc_score(s5_mae > 10, pool_scores)),
        "accepted_violation_rate": {
            str(limit): float((s5_mae[accepted] > limit).mean()) for limit in (2, 5, 10, 20)
        },
    }

    np.savez_compressed(
        output_dir / "real_predictions.npz",
        s4_calibration_mean=cal_mean, s4_calibration_std=cal_std,
        s4_test_mean=src_mean, s4_test_std=src_std,
        s5_mean=s5_mean, s5_std=s5_std, s5_ood=s5_ood,
        s5_risk=pool_scores, s5_case=s5["case"].astype(str),
    )
    (output_dir / "real_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plots(output_dir, s5_mean, s5_std, s5_ood, s5["features"], s5["truth"], s5["case"], pool_scores)
    return report


def make_plots(output_dir: Path, mean: np.ndarray, std: np.ndarray, ood: np.ndarray,
               features: np.ndarray, truth: np.ndarray, cases: np.ndarray, scores: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mae = np.abs(mean - truth).mean(axis=(1, 2))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, values, title in zip(axes, [std.mean(axis=(1, 2)), ood, scores],
                                 ["Ensemble disagreement", "OOD distance", "Fused risk"]):
        ax.scatter(values, mae, s=4, alpha=0.25)
        ax.set_xlabel(title)
        ax.set_ylabel("MAE (K)")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "risk_vs_error.png", dpi=140)
    plt.close(fig)

    idx = int(np.argmax(scores))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, field, title in zip(axes, [truth[idx], mean[idx], np.abs(mean[idx] - truth[idx])],
                                ["Ground truth", "RFF prediction", "Absolute error"]):
        im = ax.imshow(field, cmap="inferno")
        ax.set_title(f"{title}\n{cases[idx]}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output_dir / "highest_risk_case.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "OpenTherm" / "datasets")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "real_results")
    parser.add_argument("--n-features", type=int, default=256)
    args = parser.parse_args()
    run_pipeline(args.data_root, args.output_dir, args.n_features)


if __name__ == "__main__":
    main()
