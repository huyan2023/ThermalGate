"""Core selective-simulation loop for the ThermalGate demo.

The module is intentionally independent from the web layer. A real OpenTherm
predictor can replace RFFEnsemble without changing the gate or metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import json

import numpy as np


@dataclass
class ThermalSample:
    sample_id: str
    package_id: str
    features: np.ndarray
    truth: np.ndarray
    split: str = "test"


@dataclass
class Prediction:
    mean: np.ndarray
    std: np.ndarray
    ood_score: np.ndarray


@dataclass
class GateResult:
    accepted: np.ndarray
    scores: np.ndarray
    threshold: float
    calibration_error: float


@dataclass
class ExperimentResult:
    strategy: str
    budget: int
    metrics: Dict[str, float]
    queried_indices: List[int]
    final_prediction: np.ndarray
    final_accepted: np.ndarray
    initial_prediction: np.ndarray
    initial_accepted: np.ndarray
    scores: np.ndarray


def temperature_metrics(prediction: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError("prediction and truth must both have shape (N, H, W)")
    error = pred - ref
    mae = np.abs(error).mean(axis=(1, 2))
    rmse = np.sqrt((error ** 2).mean(axis=(1, 2)))
    maxae = np.abs(error).max(axis=(1, 2))
    etmax = np.abs(pred.max(axis=(1, 2)) - ref.max(axis=(1, 2)))
    top50 = []
    for p, r in zip(pred, ref):
        idx = np.argpartition(r.ravel(), -min(50, r.size))[-min(50, r.size):]
        top50.append(np.abs(p.ravel()[idx] - r.ravel()[idx]).mean())
    return {
        "MAE": float(mae.mean()),
        "RMSE": float(rmse.mean()),
        "MaxAE": float(maxae.mean()),
        "ETmax": float(etmax.mean()),
        "Top50": float(np.mean(top50)),
        "P95_MAE": float(np.quantile(mae, 0.95)),
    }


def make_synthetic_dataset(seed: int = 7) -> Dict[str, List[ThermalSample]]:
    """Generate a small, deterministic 2.5D-like thermal surrogate dataset.

    This is demonstration data, not a HotSpot substitute. Source and target
    packages deliberately differ in size, power density, and cooling.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:32j, -1:1:32j]
    data: Dict[str, List[ThermalSample]] = {"train": [], "calibration": [], "test": []}
    for package in range(8):
        split = "train" if package < 5 else ("calibration" if package < 6 else "test")
        size = 30 + package * (2.8 if package >= 6 else 1.2)
        base_k = 2.8 + 0.18 * package
        count = 70 if split == "train" else 45
        for i in range(count):
            power = rng.uniform(45, 150) * (1.0 + 0.08 * package)
            x1, y1, x2, y2 = rng.uniform(-0.55, 0.55, 4)
            k = base_k * rng.uniform(0.8, 1.2)
            ambient = rng.uniform(298, 328)
            h = rng.uniform(700, 16000)
            width1 = rng.uniform(0.16, 0.34)
            width2 = rng.uniform(0.12, 0.28)
            utilization = rng.uniform(0.35, 0.67)
            cooling = 1.0 + 2.2 / np.sqrt(h / 1000)
            conduction = np.clip(3.0 / k, 0.55, 1.8)
            spread = np.exp(-((xx - x1) ** 2 + (yy - y1) ** 2) / (2 * width1 ** 2))
            spread += 0.75 * np.exp(-((xx - x2) ** 2 + (yy - y2) ** 2) / (2 * width2 ** 2))
            rise = power * 0.055 * cooling * conduction * (0.65 + spread)
            rise += power * 0.012 * conduction
            truth = ambient + rise
            features = np.array([
                power, x1, y1, x2, y2, k, ambient, h,
                width1, width2, size, utilization,
            ], dtype=np.float32)
            data[split].append(ThermalSample(
                sample_id=f"p{package}-s{i}", package_id=f"package-{package}",
                features=features, truth=truth.astype(np.float32), split=split,
            ))
    return data


class RFFEnsemble:
    """Random-Fourier-feature ridge ensemble; fast enough for a CPU demo.

    It is a stand-in for an arbitrary thermal surrogate. The prediction contract
    is the same one an OpenTherm U-FNO/Therm-FM adapter should implement.
    """
    def __init__(self, n_features: int = 384, ensemble_size: int = 3, seed: int = 11):
        self.n_features = n_features
        self.ensemble_size = ensemble_size
        self.seed = seed
        self.models: List[dict] = []
        self.mean: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None
        self.reference_center: Optional[np.ndarray] = None
        self.target_mean: float = 0.0

    def _features(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale

    def fit(self, samples: Sequence[ThermalSample], sample_weight: Optional[np.ndarray] = None) -> "RFFEnsemble":
        x = np.stack([s.features for s in samples])
        y = np.stack([s.truth for s in samples])
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0) + 1e-6
        self.reference_center = self.mean.copy()
        z = self._features(x)
        target = y.reshape(len(y), -1).astype(np.float64)
        self.target_mean = float(target.mean())
        target = target - self.target_mean
        weights = np.ones(len(samples)) if sample_weight is None else np.asarray(sample_weight)
        rng = np.random.default_rng(self.seed)
        self.models = []
        for _ in range(self.ensemble_size):
            w = rng.normal(size=(x.shape[1], self.n_features)) / np.sqrt(x.shape[1])
            b = rng.uniform(0, 2 * np.pi, size=self.n_features)
            phi = np.concatenate([np.cos(z @ w + b), np.sin(z @ w + b)], axis=1)
            phi = np.concatenate([phi, np.ones((len(phi), 1))], axis=1)
            regularization = 2.0 * np.eye(phi.shape[1])
            coef = np.linalg.solve(phi.T @ (phi * weights[:, None]) + regularization,
                                   phi.T @ (target * weights[:, None]))
            self.models.append({"w": w, "b": b, "coef": coef})
        return self

    def predict(self, samples: Sequence[ThermalSample]) -> Prediction:
        if not self.models:
            raise RuntimeError("fit must be called before predict")
        x = np.stack([s.features for s in samples])
        z = self._features(x)
        outputs = []
        for model in self.models:
            phi = np.concatenate([np.cos(z @ model["w"] + model["b"]),
                                  np.sin(z @ model["w"] + model["b"])], axis=1)
            phi = np.concatenate([phi, np.ones((len(phi), 1))], axis=1)
            outputs.append((phi @ model["coef"]).reshape(-1, 32, 32) + self.target_mean)
        stack = np.stack(outputs)
        distance = np.linalg.norm((x - self.reference_center) / self.scale, axis=1)
        return Prediction(stack.mean(axis=0), stack.std(axis=0), distance.astype(np.float32))


class CachedPredictor:
    """Use exported OpenTherm predictions without loading a large checkpoint.

    NPZ contract: mean (N,H,W), std (N,H,W), sample_id (N,).
    """
    def __init__(self, mean: np.ndarray, std: np.ndarray, sample_ids: Sequence[str],
                 train_features: Optional[np.ndarray] = None):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.sample_ids = list(sample_ids)
        self.center = None if train_features is None else train_features.mean(axis=0)
        self.scale = None if train_features is None else train_features.std(axis=0) + 1e-6

    @classmethod
    def from_npz(cls, path: str | Path) -> "CachedPredictor":
        with np.load(path) as data:
            return cls(data["mean"], data["std"], data["sample_id"].astype(str))

    def predict(self, samples: Sequence[ThermalSample]) -> Prediction:
        lookup = {sid: i for i, sid in enumerate(self.sample_ids)}
        try:
            idx = [lookup[s.sample_id] for s in samples]
        except KeyError as exc:
            raise ValueError(f"Missing cached prediction for {exc.args[0]}") from exc
        if self.center is None:
            ood = np.zeros(len(samples), dtype=np.float32)
        else:
            x = np.stack([s.features for s in samples])
            ood = np.linalg.norm((x - self.center) / self.scale, axis=1)
        return Prediction(self.mean[idx], self.std[idx], ood)


def _standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    med = np.median(values)
    spread = np.quantile(values, 0.75) - np.quantile(values, 0.25)
    return (values - med) / (spread + 1e-6)


def gate_scores(prediction: Prediction, features: Optional[np.ndarray] = None) -> np.ndarray:
    """Risk score combining disagreement, OOD distance, and a physics proxy.

    No labels are used. The proxy compares predicted temperature rise per watt
    with its calibration distribution; it can later be replaced by a compact
    thermal-resistance model using materials and cooling conditions.
    """
    disagreement = _standardize(prediction.std.mean(axis=(1, 2)))
    ood = _standardize(prediction.ood_score)
    if features is None:
        physics = np.zeros(len(disagreement))
    else:
        power = np.asarray(features)[:, 0] + 1e-6
        rise_per_watt = (prediction.mean.mean(axis=(1, 2)) - 298.15) / power
        physics = _standardize(rise_per_watt)
    return 0.45 * disagreement + 0.35 * ood + 0.20 * physics


def calibrate_gate(scores: np.ndarray, sample_mae: np.ndarray,
                   target_accept_rate: float = 0.65) -> GateResult:
    if not 0 < target_accept_rate < 1:
        raise ValueError("target_accept_rate must be between 0 and 1")
    q = min(1.0, np.ceil((len(scores) + 1) * target_accept_rate) / len(scores))
    threshold = float(np.quantile(scores, q))
    accepted = scores <= threshold
    calibration_error = float(np.quantile(sample_mae[accepted], 0.9)) if accepted.any() else float("inf")
    return GateResult(accepted, scores, threshold, calibration_error)


def select_queries(samples: Sequence[ThermalSample], scores: np.ndarray,
                   prediction: np.ndarray, budget: int, strategy: str) -> List[int]:
    if strategy == "none":
        return []
    if strategy == "random":
        return np.random.default_rng(19).choice(len(samples), size=budget, replace=False).tolist()
    if strategy == "risk":
        peak_risk = _standardize(prediction.max(axis=(1, 2)))
        utility = _standardize(scores) + 0.35 * peak_risk
        return np.argsort(-utility, kind="stable")[:budget].tolist()
    raise ValueError(f"Unknown strategy: {strategy}")


def run_experiment(samples: Sequence[ThermalSample], model: RFFEnsemble,
                   oracle: Callable[[Sequence[ThermalSample]], np.ndarray],
                   strategy: str = "risk", budget_fraction: float = 0.15,
                   feedback: bool = True, error_limit: float = 2.0,
                   train_samples: Optional[Sequence[ThermalSample]] = None,
                   calibration_samples: Optional[Sequence[ThermalSample]] = None) -> ExperimentResult:
    initial = model.predict(samples)
    truth = np.stack([s.truth for s in samples])
    if calibration_samples is None:
        raise ValueError("calibration_samples are required")
    cal_pred = model.predict(calibration_samples)
    cal_truth = np.stack([s.truth for s in calibration_samples])
    cal_features = np.stack([s.features for s in calibration_samples])
    test_features = np.stack([s.features for s in samples])
    cal_mae = np.abs(cal_pred.mean - cal_truth).mean(axis=(1, 2))
    gate = calibrate_gate(gate_scores(cal_pred, cal_features), cal_mae)
    scores = gate_scores(initial, test_features)
    accepted = scores <= gate.threshold
    budget = int(round(len(samples) * budget_fraction))
    queried = select_queries(samples, scores, initial.mean, budget, strategy)

    final_prediction = initial.mean.copy()
    if queried:
        queried_samples = [samples[i] for i in queried]
        final_prediction[queried] = oracle(queried_samples)
        if feedback and train_samples is not None:
            weights = np.ones(len(train_samples) + len(queried))
            weights[-len(queried):] = 4.0
            model.fit(list(train_samples) + queried_samples, sample_weight=weights)
            updated = model.predict(samples)
            untouched = np.ones(len(samples), dtype=bool)
            untouched[queried] = False
            final_prediction[untouched] = updated.mean[untouched]
            updated_cal = model.predict(calibration_samples)
            updated_cal_mae = np.abs(updated_cal.mean - cal_truth).mean(axis=(1, 2))
            updated_gate = calibrate_gate(gate_scores(updated_cal, cal_features), updated_cal_mae)
            scores = gate_scores(updated, test_features)
            accepted = scores <= updated_gate.threshold

    metrics = temperature_metrics(final_prediction, truth)
    accepted_mae = np.abs(final_prediction - truth).mean(axis=(1, 2))
    metrics.update({
        "samples": len(samples),
        "simulation_calls": len(queried),
        "simulation_reduction": 1.0 - len(queried) / len(samples),
        "accept_rate": float(accepted.mean()),
        "accepted_MAE": float(accepted_mae[accepted].mean()) if accepted.any() else 0.0,
        "violation_rate": float((accepted_mae[accepted] > error_limit).mean()) if accepted.any() else 0.0,
        "gate_threshold": float(gate.threshold),
    })
    initial_accepted = gate_scores(initial, test_features) <= gate.threshold
    return ExperimentResult(strategy, len(queried), metrics, queried, final_prediction,
                            accepted, initial.mean, initial_accepted, scores)


def image_as_png(array: np.ndarray, cmap: str = "inferno") -> bytes:
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.2, 2.7), dpi=110)
    im = ax.imshow(array, cmap=cmap)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def result_to_dict(result: ExperimentResult, samples: Sequence[ThermalSample]) -> dict:
    import base64
    encode = lambda image: base64.b64encode(image_as_png(image)).decode("ascii")
    idx = int(np.argmax(result.scores))
    error = np.abs(result.final_prediction[idx] - samples[idx].truth)
    return {
        "strategy": result.strategy,
        "budget": result.budget,
        "metrics": result.metrics,
        "queried_indices": result.queried_indices,
        "example": {
            "sample_id": samples[idx].sample_id,
            "package_id": samples[idx].package_id,
            "accepted": bool(result.final_accepted[idx]),
            "truth": encode(samples[idx].truth),
            "prediction": encode(result.final_prediction[idx]),
            "error": encode(error),
        },
        "provenance": "synthetic demonstration data; not HotSpot labels",
    }


def save_report(path: str | Path, results: Sequence[ExperimentResult]) -> None:
    payload = [{ "strategy": r.strategy, "budget": r.budget, "metrics": r.metrics,
                 "queried_indices": r.queried_indices} for r in results]
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
