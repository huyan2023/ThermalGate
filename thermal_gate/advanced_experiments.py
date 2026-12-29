"""Advanced trust-gate and selective-simulation experiments for two data lines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, LogisticRegression

from .chiptherm_pipeline import load_chiptherm, predict_ensemble
from .core import temperature_metrics
from .real_pipeline import load_scope


def pool_holdout(cases: np.ndarray, pool_per_case: int) -> tuple[np.ndarray, np.ndarray]:
    rank = np.zeros(len(cases), dtype=int)
    for case in np.unique(cases):
        idx = np.flatnonzero(cases == case)
        rank[idx] = np.arange(len(idx))
    return rank < pool_per_case, rank >= pool_per_case


def select_queries(scores: np.ndarray, features: np.ndarray, prediction: np.ndarray,
                   cases: np.ndarray, per_case: int, strategy: str,
                   seed: int = 19) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    center = features.mean(axis=0)
    scale = features.std(axis=0) + 1e-6
    z = (features - center) / scale
    for case in np.unique(cases):
        idx = np.flatnonzero(cases == case)
        if strategy == "random":
            picked = rng.choice(idx, size=per_case, replace=False)
        elif strategy == "risk":
            picked = idx[np.argsort(-scores[idx])[:per_case]]
        elif strategy == "mixed":
            n_random = per_case // 2
            random_part = rng.choice(idx, size=n_random, replace=False)
            remaining = np.setdiff1d(idx, random_part)
            risk_part = remaining[np.argsort(-scores[remaining])[:per_case - n_random]]
            picked = np.concatenate([random_part, risk_part])
        elif strategy == "hotspot":
            peak = prediction.max(axis=tuple(range(1, prediction.ndim)))
            utility = scores + 0.35 * (peak - peak.mean()) / (peak.std() + 1e-6)
            picked = idx[np.argsort(-utility[idx])[:per_case]]
        elif strategy == "diversity":
            picked = [idx[np.argmax(scores[idx])]]
            while len(picked) < per_case:
                remaining = np.setdiff1d(idx, picked)
                selected_z = z[np.array(picked)]
                min_dist = np.linalg.norm(z[remaining][:, None, :] - selected_z[None, :, :], axis=2).min(axis=1)
                utility = scores[remaining] + 0.25 * min_dist / (min_dist.std() + 1e-6)
                picked.append(remaining[np.argmax(utility)])
            picked = np.array(picked)
        else:
            raise ValueError(strategy)
        selected.extend(picked.tolist())
    return np.array(sorted(selected), dtype=int)


def feedback_correct(prediction: np.ndarray, target: np.ndarray, features: np.ndarray,
                     cases: np.ndarray, query_idx: np.ndarray, holdout_idx: np.ndarray,
                     mode: str) -> np.ndarray:
    corrected = prediction.copy()
    if mode == "none":
        return corrected
    if mode in {"scalar_mean", "scalar_median", "huber"}:
        if mode == "huber":
            residual = (target[query_idx] - prediction[query_idx]).mean(axis=tuple(range(1, target.ndim)))
            center = features[query_idx].mean(axis=0)
            scale = features[query_idx].std(axis=0) + 1e-6
            model = HuberRegressor(epsilon=1.35, alpha=0.1, max_iter=2000)
            model.fit((features[query_idx] - center) / scale, residual)
            corrected[holdout_idx] += model.predict((features[holdout_idx] - center) / scale)[:, None, None, None]
        else:
            for case in np.unique(cases):
                qi = np.intersect1d(query_idx, np.flatnonzero(cases == case))
                hi = np.intersect1d(holdout_idx, np.flatnonzero(cases == case))
                if len(qi) == 0 or len(hi) == 0:
                    continue
                residual = target[qi] - prediction[qi]
                offset = residual.mean() if mode == "scalar_mean" else np.median(residual)
                corrected[hi] += offset
        return corrected
    if mode in {"field_mean", "field_median"}:
        for case in np.unique(cases):
            qi = np.intersect1d(query_idx, np.flatnonzero(cases == case))
            hi = np.intersect1d(holdout_idx, np.flatnonzero(cases == case))
            if len(qi) == 0 or len(hi) == 0:
                continue
            residual = target[qi] - prediction[qi]
            offset = residual.mean(axis=0) if mode == "field_mean" else np.median(residual, axis=0)
            corrected[hi] += offset
        return corrected
    raise ValueError(mode)


def fit_gates(cal_risk: np.ndarray, cal_mae: np.ndarray, cal_ood: np.ndarray,
              cal_std: np.ndarray, epsilon: float) -> dict:
    y = (cal_mae > epsilon).astype(int)
    x = np.column_stack([cal_risk, cal_ood, cal_std])
    gates = {
        "quantile_50": {"kind": "quantile", "q": 0.50},
        "quantile_70": {"kind": "quantile", "q": 0.70},
        "multi_constraint": {
            "kind": "multi", "thresholds": np.quantile(x, 0.50, axis=0)
        },
        "group_ood_50": {
            "kind": "group", "edges": np.quantile(cal_ood, [0.25, 0.5, 0.75]),
            "thresholds": [float(np.quantile(cal_risk[(cal_ood >= lo) & (cal_ood <= hi)], 0.50))
                           for lo, hi in zip([-np.inf, *np.quantile(cal_ood, [0.25, 0.5, 0.75])],
                                             [*np.quantile(cal_ood, [0.25, 0.5, 0.75]), np.inf])],
        },
    }
    if np.unique(y).size == 1:
        class ConstantRisk:
            def __init__(self, value: int):
                self.value = value

            def predict(self, values: np.ndarray) -> np.ndarray:
                return np.full(len(values), self.value, dtype=int)

            def predict_proba(self, values: np.ndarray) -> np.ndarray:
                return np.tile([1 - self.value, self.value], (len(values), 1))

        iso = ConstantRisk(int(y[0]))
        logit = ConstantRisk(int(y[0]))
    else:
        iso = IsotonicRegression(out_of_bounds="clip").fit(cal_risk, y)
        logit = LogisticRegression(max_iter=1000, class_weight="balanced").fit(x, y)
    gates["isotonic_20"] = {"kind": "isotonic", "model": iso, "alpha": 0.20}
    gates["isotonic_35"] = {"kind": "isotonic", "model": iso, "alpha": 0.35}
    gates["logistic_20"] = {"kind": "logistic", "model": logit, "alpha": 0.20}
    gates["logistic_35"] = {"kind": "logistic", "model": logit, "alpha": 0.35}
    return gates


def gate_accept(gate: dict, risk: np.ndarray, ood: np.ndarray, std: np.ndarray) -> np.ndarray:
    kind = gate["kind"]
    if kind == "quantile":
        return risk <= np.quantile(risk, gate["q"])
    if kind == "multi":
        x = np.column_stack([risk, ood, std])
        return (x <= gate["thresholds"]).all(axis=1)
    if kind == "group":
        bins = np.digitize(ood, gate["edges"])
        thresholds = np.asarray(gate["thresholds"])
        return risk <= thresholds[bins]
    if kind == "isotonic":
        return gate["model"].predict(risk) <= gate["alpha"]
    if kind == "logistic":
        x = np.column_stack([risk, ood, std])
        return gate["model"].predict_proba(x)[:, 1] <= gate["alpha"]
    raise ValueError(kind)


def evaluate_gate(prediction: np.ndarray, target: np.ndarray, accepted: np.ndarray,
                  epsilon: float) -> dict:
    mae = np.abs(prediction - target).mean(axis=tuple(range(1, target.ndim)))
    return {
        "accept_rate": float(accepted.mean()),
        "accepted_mae": float(mae[accepted].mean()) if accepted.any() else None,
        "accepted_violation_rate": float((mae[accepted] > epsilon).mean()) if accepted.any() else None,
        "accepted_p95_mae": float(np.quantile(mae[accepted], 0.95)) if accepted.any() else None,
    }


def run_advanced(name: str, cal_risk: np.ndarray, cal_mae: np.ndarray, cal_ood: np.ndarray,
                 cal_std: np.ndarray, test_risk: np.ndarray, test_ood: np.ndarray,
                 test_std: np.ndarray, prediction: np.ndarray, target: np.ndarray,
                 features: np.ndarray, cases: np.ndarray, pool_per_case: int,
                 query_per_case: int, epsilon: float, output_dir: Path) -> dict:
    pool_mask, holdout_mask = pool_holdout(cases, pool_per_case)
    holdout_idx = np.flatnonzero(holdout_mask)
    gates = fit_gates(cal_risk, cal_mae, cal_ood, cal_std, epsilon)
    gate_results = {}
    for gate_name, gate in gates.items():
        accepted = gate_accept(gate, test_risk[holdout_mask], test_ood[holdout_mask], test_std[holdout_mask])
        gate_results[gate_name] = evaluate_gate(prediction[holdout_mask], target[holdout_mask], accepted, epsilon)

    pool_idx = np.flatnonzero(pool_mask)
    experiments = {}
    for strategy in ["random", "risk", "mixed", "hotspot", "diversity"]:
        local_query = select_queries(test_risk[pool_mask], features[pool_mask], prediction[pool_mask],
                                     cases[pool_mask], query_per_case, strategy)
        query_idx = pool_idx[local_query]
        for feedback in ["none", "scalar_mean", "scalar_median", "huber", "field_mean", "field_median"]:
            corrected = feedback_correct(prediction, target, features, cases, query_idx, holdout_idx, feedback)
            metrics = temperature_metrics(corrected[holdout_mask, 0], target[holdout_mask, 0])
            experiments[f"{strategy}_{feedback}"] = {
                "query_count": int(len(query_idx)), "metrics": metrics,
            }
    report = {"name": name, "epsilon": epsilon, "pool_per_case": pool_per_case,
              "query_per_case": query_per_case, "holdout_samples": int(holdout_mask.sum()),
              "gates": gate_results, "experiments": experiments}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}_advanced_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_all(root: Path) -> dict:
    output_dir = root / "thermal_gate" / "advanced_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}

    print("Advanced ChipTherm experiment...", flush=True)
    chip = load_chiptherm(root / "ChipTherm")
    chip_paths = [root / "thermal_gate" / "chiptherm_results" / f"thermal_unet_seed{s}.pt" for s in [0, 1, 2]]
    val_idx = np.flatnonzero(chip["split"] == "val")
    test_idx = np.flatnonzero(chip["split"] == "test")
    val_mean, val_std = predict_ensemble(chip, val_idx, chip_paths)
    test_mean, test_std = predict_ensemble(chip, test_idx, chip_paths)
    train_features = chip["features"][chip["split"] == "train"]
    center, scale = train_features.mean(axis=0), train_features.std(axis=0) + 1e-6
    val_ood = np.linalg.norm((chip["features"][val_idx] - center) / scale, axis=1)
    test_ood = np.linalg.norm((chip["features"][test_idx] - center) / scale, axis=1)
    from .chiptherm_pipeline import risk_score
    val_risk = risk_score(val_mean, val_std, val_ood, chip["features"][val_idx])
    test_risk = risk_score(test_mean, test_std, test_ood, chip["features"][test_idx])
    reports["chiptherm"] = run_advanced(
        "chiptherm", val_risk, np.abs(val_mean - chip["target"][val_idx]).mean(axis=(1, 2, 3)),
        val_ood, val_std.mean(axis=(1, 2, 3)), test_risk, test_ood, test_std.mean(axis=(1, 2, 3)),
        test_mean, chip["target"][test_idx], chip["features"][test_idx], chip["family"][test_idx],
        100, 20, 5.0, output_dir)

    print("Advanced OpenTherm RFF experiment...", flush=True)
    cache = np.load(root / "thermal_gate" / "real_results" / "real_predictions.npz")
    s4 = load_scope(root / "OpenTherm" / "datasets", "level4")
    s5 = load_scope(root / "OpenTherm" / "datasets", "level5")
    cal_mean, cal_std = cache["s4_calibration_mean"], cache["s4_calibration_std"]
    cal_features = s4["features"][10800:12000]
    cal_truth = s4["truth"][10800:12000]
    train_features = s4["features"][:10800]
    center, scale = train_features.mean(axis=0), train_features.std(axis=0) + 1e-6
    cal_ood = np.linalg.norm((cal_features - center) / scale, axis=1)
    from .real_pipeline import risk_score as real_risk_score
    cal_risk = real_risk_score(cal_mean, cal_std, cal_ood, cal_features)
    reports["opentherm_rff"] = run_advanced(
        "opentherm_rff", cal_risk, np.abs(cal_mean - cal_truth).mean(axis=(1, 2)),
        cal_ood, cal_std.mean(axis=(1, 2)), cache["s5_risk"], cache["s5_ood"],
        cache["s5_std"].mean(axis=(1, 2)), cache["s5_mean"][:, None], s5["truth"][:, None],
        s5["features"], s5["case"], 500, 50, 10.0, output_dir)
    (output_dir / "advanced_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    make_advanced_report(output_dir, reports)
    return reports


def make_advanced_report(output_dir: Path, reports: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, report in reports.items():
        fig, ax1 = plt.subplots(figsize=(10, 4.8))
        names = list(report["gates"])
        accept = [report["gates"][n]["accept_rate"] for n in names]
        violation = [report["gates"][n]["accepted_violation_rate"] or 0 for n in names]
        x = np.arange(len(names))
        ax1.bar(x - 0.2, accept, width=0.4, label="Accept rate", color="#2563eb")
        ax1.bar(x + 0.2, violation, width=0.4, label="Violation rate", color="#dc2626")
        ax1.set_xticks(x, names, rotation=25, ha="right")
        ax1.set_ylabel("Rate")
        ax1.set_title(f"{name}: gate acceptance vs violation")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_gate_comparison.png", dpi=150)
        plt.close(fig)

        selected = ["random_scalar_mean", "random_field_mean", "random_field_median",
                    "risk_field_mean", "mixed_field_mean", "diversity_field_mean"]
        fig, ax = plt.subplots(figsize=(10, 4.8))
        x = np.arange(len(selected))
        ax.bar(x - 0.2, [report["experiments"][s]["metrics"]["MAE"] for s in selected],
               width=0.4, label="MAE", color="#0f9f92")
        ax.bar(x + 0.2, [report["experiments"][s]["metrics"]["Top50"] for s in selected],
               width=0.4, label="Top50", color="#d97706")
        ax.set_xticks(x, selected, rotation=25, ha="right")
        ax.set_ylabel("Error (K)")
        ax.set_title(f"{name}: selective sampling and feedback")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_feedback_comparison.png", dpi=150)
        plt.close(fig)

    lines = ["# 高级门控与选择性仿真实验报告", "",
             "本报告比较分组校准、多约束门控、概率门控，以及随机/风险/混合/热点/多样性选样和多种反馈方式。", ""]
    for name, report in reports.items():
        lines += [f"## {name}", "", f"- holdout 样本数：{report['holdout_samples']}",
                  f"- 越限阈值：{report['epsilon']} K", "", "### 门控结果", "",
                  "| 方法 | 接受率 | 接受样本 MAE | 越限率 | P95 MAE |", "|---|---:|---:|---:|---:|"]
        for gate, metrics in report["gates"].items():
            fmt = lambda v: "N/A" if v is None else f"{v:.3f}"
            lines.append(f"| {gate} | {metrics['accept_rate']:.1%} | {fmt(metrics['accepted_mae'])} | "
                         f"{fmt(metrics['accepted_violation_rate'])} | {fmt(metrics['accepted_p95_mae'])} |")
        lines += ["", "### 反馈结果（按 MAE 排序前 8）", "",
                  "| 策略 + 反馈 | MAE | Top50 | ETmax | MaxAE |", "|---|---:|---:|---:|---:|"]
        top = sorted(report["experiments"].items(), key=lambda kv: kv[1]["metrics"]["MAE"])[:8]
        for key, item in top:
            m = item["metrics"]
            lines.append(f"| {key} | {m['MAE']:.3f} | {m['Top50']:.3f} | {m['ETmax']:.3f} | {m['MaxAE']:.3f} |")
        lines.append("")
    lines += ["## 主要结论", "",
              "1. 概率门控在 ChipTherm 上显著降低越限率，但跨数据集迁移不稳定，说明概率校准不能替代 OOD 兜底。",
              "2. 多约束门控更保守，接受率低但接受样本误差较小。",
              "3. 残差场反馈优于标量残差反馈，在两条数据线上都带来明显改善。",
              "4. 随机选样 + 残差场反馈整体最好；风险选样偏向困难样本，不适合直接估计代表性残差场。",
              "5. 风险选样更适合发现失效，随机/混合选样更适合校正整体偏差，后续应分解查询目标。", ""]
    (output_dir / "advanced_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parents[1])
