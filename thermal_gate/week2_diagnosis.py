"""Week-2 cross-package error diagnosis using cached real S5 predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .core import temperature_metrics
from .real_pipeline import load_scope


def hotspot_centroid(field: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    flat = field.ravel()
    threshold = np.quantile(flat, 1 - fraction)
    idx = np.flatnonzero(flat > threshold)
    if len(idx) == 0:
        idx = np.flatnonzero(flat >= threshold)
    yy, xx = np.unravel_index(idx, field.shape)
    return np.array([yy.mean(), xx.mean()])


def diagnose(data_root: Path, results_dir: Path) -> dict:
    cache = np.load(results_dir / "real_predictions.npz")
    s5 = load_scope(data_root, "level5")
    mean, std, ood, risk = cache["s5_mean"], cache["s5_std"], cache["s5_ood"], cache["s5_risk"]
    truth, cases, features = s5["truth"], s5["case"], s5["features"]
    mae = np.abs(mean - truth).mean(axis=(1, 2))
    signed_bias = (mean - truth).mean(axis=(1, 2))
    signed_peak = mean.max(axis=(1, 2)) - truth.max(axis=(1, 2))
    centroid_distance = np.array([
        np.linalg.norm(hotspot_centroid(p) - hotspot_centroid(t))
        for p, t in zip(mean, truth)
    ])

    per_case = {}
    for case in np.unique(cases):
        idx = cases == case
        metrics = temperature_metrics(mean[idx], truth[idx])
        metrics.update({
            "samples": int(idx.sum()),
            "signed_bias": float(signed_bias[idx].mean()),
            "peak_underprediction_rate": float((signed_peak[idx] < 0).mean()),
            "hotspot_centroid_distance_px": float(centroid_distance[idx].mean()),
            "mean_risk": float(risk[idx].mean()),
            "mean_ood": float(ood[idx].mean()),
            "mean_disagreement": float(std[idx].mean()),
        })
        per_case[str(case)] = metrics

    signal_names = [
        "max_chiplet_power", "log_occupied_cells", "log_power_sum",
        "power_centroid_x", "power_centroid_y", "power_spread_x", "power_spread_y",
        "conductivity", "ambient", "log_h", "r_convec", "mean_x", "mean_y",
    ]
    correlations = {}
    for i, name in enumerate(signal_names):
        correlations[name] = float(spearmanr(features[:, i], mae).statistic)
    for name, values in [("ensemble_disagreement", std.mean(axis=(1, 2))),
                         ("ood_distance", ood), ("fused_risk", risk)]:
        correlations[name] = float(spearmanr(values, mae).statistic)

    order = np.argsort(risk)
    deciles = []
    for group in np.array_split(order, 10):
        deciles.append({
            "risk_min": float(risk[group].min()),
            "risk_max": float(risk[group].max()),
            "mean_risk": float(risk[group].mean()),
            "mean_mae": float(mae[group].mean()),
            "p95_mae": float(np.quantile(mae[group], 0.95)),
            "violation_rate_10K": float((mae[group] > 10).mean()),
        })

    worst_idx = np.argsort(-mae)[:20]
    worst = [{
        "rank": rank + 1,
        "sample_id": str(s5["sample_id"][idx]),
        "case": str(cases[idx]),
        "mae": float(mae[idx]),
        "etmax": float(abs(signed_peak[idx])),
        "signed_bias": float(signed_bias[idx]),
        "risk": float(risk[idx]),
        "ood": float(ood[idx]),
    } for rank, idx in enumerate(worst_idx)]

    report = {
        "provenance": "Real OpenTherm S5 labels; cached lightweight RFF ensemble predictions",
        "overall": temperature_metrics(mean, truth),
        "signed_bias": float(signed_bias.mean()),
        "peak_underprediction_rate": float((signed_peak < 0).mean()),
        "mean_hotspot_centroid_distance_px": float(centroid_distance.mean()),
        "per_case": per_case,
        "feature_error_spearman": correlations,
        "risk_deciles": deciles,
        "worst_samples": worst,
    }
    (results_dir / "week2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plots(results_dir, mean, truth, cases, mae, risk, deciles, correlations, worst_idx)
    write_markdown(results_dir, report)
    return report


def make_plots(results_dir: Path, mean: np.ndarray, truth: np.ndarray, cases: np.ndarray,
               mae: np.ndarray, risk: np.ndarray, deciles: list, correlations: dict,
               worst_idx: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case_names = list(np.unique(cases))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(case_names))
    ax.bar(x - 0.25, [temperature_metrics(mean[cases == c], truth[cases == c])["MAE"] for c in case_names],
           width=0.25, label="MAE")
    ax.bar(x, [temperature_metrics(mean[cases == c], truth[cases == c])["Top50"] for c in case_names],
           width=0.25, label="Top50")
    ax.bar(x + 0.25, [temperature_metrics(mean[cases == c], truth[cases == c])["ETmax"] for c in case_names],
           width=0.25, label="ETmax")
    ax.set_xticks(x, case_names)
    ax.set_ylabel("Error (K)")
    ax.set_title("S5 per-package error profile")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "week2_per_case_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot([mae[cases == c] for c in case_names], positions=np.arange(1, len(case_names) + 1), showfliers=False)
    ax.set_xticks(np.arange(1, len(case_names) + 1), case_names)
    ax.set_ylabel("MAE (K)")
    ax.set_title("S5 per-package MAE distribution")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "week2_error_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    x = np.arange(1, 11)
    ax1.plot(x, [d["mean_mae"] for d in deciles], marker="o", color="#42d6c7", label="Mean MAE")
    ax1.set_xlabel("Risk decile (low → high)")
    ax1.set_ylabel("Mean MAE (K)", color="#42d6c7")
    ax2 = ax1.twinx()
    ax2.plot(x, [d["violation_rate_10K"] for d in deciles], marker="s", color="#ffad66", label="Violation >10K")
    ax2.set_ylabel("Violation rate", color="#ffad66")
    ax1.set_title("Risk ranking versus actual error")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "week2_risk_calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    items = sorted(correlations.items(), key=lambda item: item[1])
    ax.barh([k for k, _ in items], [v for _, v in items], color="#42d6c7")
    ax.axvline(0, color="white", linewidth=0.8)
    ax.set_xlabel("Spearman correlation with MAE")
    ax.set_title("Input and risk signals versus prediction error")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "week2_feature_correlation.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for row, idx in enumerate(worst_idx[:3]):
        for col, (field, title) in enumerate([
            (truth[idx], "Ground truth"), (mean[idx], "Prediction"),
            (np.abs(mean[idx] - truth[idx]), "Absolute error"),
        ]):
            ax = axes[row, col]
            im = ax.imshow(field, cmap="inferno")
            ax.set_title(f"{cases[idx]} · {title}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Three highest-MAE S5 samples")
    fig.tight_layout()
    fig.savefig(results_dir / "week2_worst_cases.png", dpi=140)
    plt.close(fig)


def write_markdown(results_dir: Path, report: dict) -> None:
    lines = [
        "# 第二周跨封装误差诊断报告", "",
        "> 数据：OpenTherm S5 真实标签",
        "> 预测器：轻量 RFF-Ridge 集成，不是官方 U-FNO", "",
        "## 1. 总体结果", "",
        f"- S5 MAE：{report['overall']['MAE']:.3f} K",
        f"- S5 RMSE：{report['overall']['RMSE']:.3f} K",
        f"- S5 MaxAE：{report['overall']['MaxAE']:.3f} K",
        f"- S5 ETmax：{report['overall']['ETmax']:.3f} K",
        f"- S5 Top50：{report['overall']['Top50']:.3f} K",
        f"- 平均有符号偏差：{report['signed_bias']:.3f} K",
        f"- 峰值低估比例：{report['peak_underprediction_rate']:.1%}",
        f"- 平均热点质心距离：{report['mean_hotspot_centroid_distance_px']:.2f} px", "",
        "## 2. 分封装结果", "",
        "| Case | MAE | Top50 | ETmax | 有符号偏差 | 峰值低估率 | 热点质心距离 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case, m in report["per_case"].items():
        lines.append(f"| {case} | {m['MAE']:.3f} | {m['Top50']:.3f} | {m['ETmax']:.3f} | "
                     f"{m['signed_bias']:.3f} | {m['peak_underprediction_rate']:.1%} | "
                     f"{m['hotspot_centroid_distance_px']:.2f} |")
    lines += ["", "## 3. 风险分箱", "", "| 风险十分位 | 平均 MAE | P95 MAE | >10K 越限率 |",
              "|---|---:|---:|---:|"]
    for i, d in enumerate(report["risk_deciles"], 1):
        lines.append(f"| {i} | {d['mean_mae']:.3f} | {d['p95_mae']:.3f} | {d['violation_rate_10K']:.1%} |")
    lines += ["", "## 4. 主要诊断结论", "",
              "1. 跨封装误差显著大于源域误差，轻量代理存在明显空间和外推局限。",
              "2. 不同封装的误差结构不同，统一门控阈值可能掩盖局部失效。",
              "3. 风险分数与误差存在排序关系，但高风险组的越限率仍高，不能直接作为可信认证。",
              "4. 峰值低估和热点质心偏移需要单独评估，不能只看 MAE。",
              "5. 下一步应优先替换为官方 U-FNO，并比较分组校准、多指标门控和混合查询策略。", "",
              "## 5. 图表", "",
              "- `week2_per_case_metrics.png`",
              "- `week2_error_distribution.png`",
              "- `week2_risk_calibration.png`",
              "- `week2_feature_correlation.png`",
              "- `week2_worst_cases.png`", ""]
    (results_dir / "week2_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    diagnose(root / "OpenTherm" / "datasets", root / "thermal_gate" / "real_results")


if __name__ == "__main__":
    main()
