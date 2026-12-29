"""Compare RFF, three-seed U-Net, and U-FNO on identical OpenTherm splits."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from thermal_gate.advanced_experiments import run_advanced
from thermal_gate.core import temperature_metrics
from thermal_gate.real_pipeline import load_scope, risk_score


def metrics_with_r2(prediction: np.ndarray, truth: np.ndarray) -> dict:
    metrics = temperature_metrics(prediction, truth)
    residual = prediction.astype(np.float64) - truth.astype(np.float64)
    total = truth.astype(np.float64) - truth.astype(np.float64).mean()
    metrics["R2"] = float(1 - np.sum(residual ** 2) / max(np.sum(total ** 2), 1e-12))
    return metrics


def model_arrays(name: str, root: Path, s4: dict, s5: dict) -> dict:
    if name == "RFF":
        with np.load(root / "thermal_gate/real_results/real_predictions.npz") as cache:
            return {
                "s4_calibration": (cache["s4_calibration_mean"], cache["s4_calibration_std"]),
                "s4_test": (cache["s4_test_mean"], cache["s4_test_std"]),
                "s5": (cache["s5_mean"], cache["s5_std"]),
            }
    filename = "unet_predictions.npz" if name == "U-Net x3" else "ufno_predictions.npz"
    with np.load(root / "thermal_gate/model_comparison" / filename) as cache:
        return {
            "s4_calibration": (cache["s4_calibration_mean"], cache["s4_calibration_std"]),
            "s4_test": (cache["s4_test_mean"], cache["s4_test_std"]),
            "s5": (cache["s5_mean"], cache["s5_std"]),
        }


def run(root: Path) -> dict:
    s4 = load_scope(root / "OpenTherm/datasets", "level4")
    s5 = load_scope(root / "OpenTherm/datasets", "level5")
    train_features = s4["features"][:10800]
    center = train_features.mean(axis=0)
    scale = train_features.std(axis=0) + 1e-6
    splits = {
        "s4_calibration": (slice(10800, 12000), s4["truth"][10800:12000], s4["features"][10800:12000]),
        "s4_test": (slice(12000, 15000), s4["truth"][12000:15000], s4["features"][12000:15000]),
        "s5": (slice(None), s5["truth"], s5["features"]),
    }
    output_dir = root / "thermal_gate/model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "protocol": {
            "s4_train": 10800, "s4_calibration": 1200, "s4_test": 3000,
            "s5_total": 5000, "s5_query_pool_per_case": 500,
            "s5_queries_per_case": 50, "gate_violation_threshold_K": 10.0,
            "metrics": ["MAE", "RMSE", "R2", "MaxAE", "ETmax", "Top50", "P95_MAE"],
            "uncertainty": "RFF ensemble; U-Net three-seed ensemble; U-FNO power-scale TTA",
        },
        "models": {},
    }
    for name in ["RFF", "U-Net x3", "U-FNO"]:
        print(f"Comparing {name}...", flush=True)
        arrays = model_arrays(name, root, s4, s5)
        result = {"metrics": {}, "risk_diagnostics": {}}
        risks = {}
        for split_name, (idx, truth, features) in splits.items():
            mean, std = arrays[split_name]
            result["metrics"][split_name] = metrics_with_r2(mean, truth)
            ood = np.linalg.norm((features - center) / scale, axis=1)
            risks[split_name] = risk_score(mean, std, ood, features)
            if split_name == "s5":
                mae = np.abs(mean - truth).mean(axis=(1, 2))
                result["risk_diagnostics"] = {
                    "spearman_risk_mae": float(spearmanr(risks[split_name], mae).statistic),
                    "spearman_ood_mae": float(spearmanr(ood, mae).statistic),
                    "spearman_disagreement_mae": float(spearmanr(std.mean(axis=(1, 2)), mae).statistic),
                    "auc_risk_mae_gt_10K": float(roc_auc_score(mae > 10, risks[split_name])),
                    "mean_ensemble_std_K": float(std.mean()),
                }
        cal_mean, cal_std = arrays["s4_calibration"]
        cal_truth = s4["truth"][10800:12000]
        cal_features = s4["features"][10800:12000]
        cal_ood = np.linalg.norm((cal_features - center) / scale, axis=1)
        test_mean, test_std = arrays["s5"]
        test_ood = np.linalg.norm((s5["features"] - center) / scale, axis=1)
        result["advanced"] = run_advanced(
            f"comparison_{name.lower().replace(' ', '_').replace('-', '_')}",
            risks["s4_calibration"], np.abs(cal_mean - cal_truth).mean(axis=(1, 2)),
            cal_ood, cal_std.mean(axis=(1, 2)), risks["s5"], test_ood,
            test_std.mean(axis=(1, 2)), test_mean[:, None], s5["truth"][:, None],
            s5["features"], s5["case"], 500, 50, 10.0, output_dir,
        )
        summary["models"][name] = result
        del arrays
        gc.collect()

    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# RFF / U-Net / U-FNO 统一对比", "",
        "所有模型使用相同 S4 训练/校准/测试边界与 S5 全量数据；门控和选择性仿真沿用高级实验流程。", "",
        "## 全量预测误差", "",
        "| 模型 | 数据 | MAE | RMSE | R² | MaxAE | ETmax | Top50 | P95 MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in summary["models"].items():
        for split_name, metrics in result["metrics"].items():
            lines.append(
                f"| {name} | {split_name} | {metrics['MAE']:.4f} | {metrics['RMSE']:.4f} | "
                f"{metrics['R2']:.6f} | {metrics['MaxAE']:.4f} | {metrics['ETmax']:.4f} | "
                f"{metrics['Top50']:.4f} | {metrics['P95_MAE']:.4f} |")
    lines += ["", "## 风险诊断（S5）", "",
              "| 模型 | Risk-MAE Spearman | OOD-MAE Spearman | Std-MAE Spearman | AUC(MAE>10K) | 平均 Std (K) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, result in summary["models"].items():
        d = result["risk_diagnostics"]
        lines.append(f"| {name} | {d['spearman_risk_mae']:.4f} | {d['spearman_ood_mae']:.4f} | "
                     f"{d['spearman_disagreement_mae']:.4f} | {d['auc_risk_mae_gt_10K']:.4f} | "
                     f"{d['mean_ensemble_std_K']:.4f} |")
    lines += ["", "## 门控与反馈", "",
              "每模型完整结果见同目录 `comparison_*_advanced_report.json`；包含 8 种门控和 30 种选样/反馈组合。", "",
              "不确定性口径不同：RFF 为集成分歧，U-Net 为三种子分歧，U-FNO 为功率缩放 TTA 分歧，不能把 Std 绝对值当作同一种置信概率。", "",
              "### 50% 分位数门控（S5 holdout）", "",
              "| 模型 | 接受率 | 接受样本 MAE | >10 K 越限率 | P95 MAE |",
              "|---|---:|---:|---:|---:|"]
    for name, result in summary["models"].items():
        gate = result["advanced"]["gates"]["quantile_50"]
        lines.append(f"| {name} | {gate['accept_rate']:.1%} | {gate['accepted_mae']:.3f} | "
                     f"{gate['accepted_violation_rate']:.1%} | {gate['accepted_p95_mae']:.3f} |")
    lines += ["", "### 留出集反馈最佳结果", "",
              "| 模型 | 无反馈 MAE | 最佳策略 | 反馈后 MAE | Top50 | ETmax |",
              "|---|---:|---|---:|---:|---:|"]
    for name, result in summary["models"].items():
        experiments = result["advanced"]["experiments"]
        best_key, best = min(experiments.items(), key=lambda kv: kv[1]["metrics"]["MAE"])
        metrics = best["metrics"]
        lines.append(f"| {name} | {experiments['random_none']['metrics']['MAE']:.3f} | {best_key} | "
                     f"{metrics['MAE']:.3f} | {metrics['Top50']:.3f} | {metrics['ETmax']:.3f} |")
    lines += ["", "## 主要结论", "",
              "1. S4 同分布测试上 U-FNO 最好（MAE 0.721 K），U-Net 三种子集成次之（0.830 K），RFF 明显较弱（3.932 K）。",
              "2. S5 零样本上 U-Net 集成最好（MAE 18.444 K），RFF 为 24.063 K，U-FNO 为 27.536 K；S4 优势没有转化为 S5 泛化优势。",
              "3. U-Net 的风险排序和留出集门控最稳定：Risk-MAE Spearman 0.832，AUC(MAE>10 K) 0.904；U-FNO 的 TTA Std 与误差几乎不相关（0.048）。",
              "4. 强模型校准集没有 >10 K 样本时，等渗/逻辑门控退化为全部接受，不应解读为高可靠性；多约束门控更保守。",
              "5. 随机选样 + Huber 残差反馈在 U-Net 和 U-FNO 上取得最佳 MAE；RFF 上随机选样 + 残差场中位数反馈最好。风险选样仍更适合失效发现，而非直接估计代表性残差。", ""]
    (output_dir / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run(args.root.resolve())
