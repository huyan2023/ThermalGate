"""Recompute phase-2 metrics using the best single S1 3D model: Model C (seed 0)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset

from build_s1_thermalgate import (aggregate, extract_features, fit_ood, mask_array,
                                  ood_distance, predict_tta, sample_metrics, truth_array, violation)
from day1_s1_thermalgate import split_val_by_case
from day2_s1_thermalgate import (bootstrap_auroc_ci, bootstrap_mean_ci, component_risks,
                                 correct_residual, load_model, target_threshold)
from train_s1_3dunet import S1Dataset

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def run(args):
    root = args.data_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "dataset_meta.json").read_text())
    stats = meta["global_stats"]
    cases = list(meta["cases"])
    train_ds = S1Dataset(root, cases, "train", 64, 4, True, "case")
    val_ds = S1Dataset(root, cases, "val", 64, 4, True, "case")
    test_ds = S1Dataset(root, cases, "test", 64, 4, True, "case")
    gate_idx, conf_idx = split_val_by_case(val_ds.records, cases, args.seed)
    gate_ds = Subset(val_ds, gate_idx.tolist())
    conf_ds = Subset(val_ds, conf_idx.tolist())

    train_feats, _ = extract_features(train_ds, args.ood_train_samples, args.seed)
    val_feats, val_cases = extract_features(val_ds)
    test_feats, test_cases = extract_features(test_ds)
    ood = fit_ood(train_feats)
    ood_val = ood_distance(val_feats, ood)
    ood_test = ood_distance(test_feats, ood)

    model = load_model(args.checkpoint, args.device)
    pred = {}
    std = {}
    for split, ds in (("gate", gate_ds), ("conf", conf_ds), ("test", test_ds)):
        pred[split], std[split] = predict_tta(model, ds, args.device, args.batch_size, stats)
    truth_gate, truth_conf, truth_test = truth_array(gate_ds, stats), truth_array(conf_ds, stats), truth_array(test_ds, stats)
    mask_gate, mask_conf, mask_test = mask_array(gate_ds), mask_array(conf_ds), mask_array(test_ds)
    m_gate = sample_metrics(pred["gate"], truth_gate, mask_gate)
    m_conf = sample_metrics(pred["conf"], truth_conf, mask_conf)
    m_test = sample_metrics(pred["test"], truth_test, mask_test)
    v_gate, v_conf, v_test = violation(m_gate), violation(m_conf), violation(m_test)

    ref = {
        "ood": ood_val[gate_idx],
        "std": std["gate"].reshape(std["gate"].shape[0], -1).mean(1),
        "pred_max": pred["gate"].reshape(pred["gate"].shape[0], -1).max(1),
        "conc": val_feats[gate_idx, 6],
    }
    risks_gate, raw_gate = component_risks(ood_val[gate_idx], std["gate"], pred["gate"], val_feats[gate_idx], ref)
    risks_conf, raw_conf = component_risks(ood_val[conf_idx], std["conf"], pred["conf"], val_feats[conf_idx], ref)
    risks_test, raw_test = component_risks(ood_test, std["test"], pred["test"], test_feats, ref)

    # Gate ablation on primary model
    ablation = {}
    for name, r_cal in risks_gate.items():
        r_test = risks_test[name]
        thr = target_threshold(r_cal, v_gate, args.max_violation)
        accepted = r_test <= thr
        ablation[name] = {
            "threshold": thr,
            "accept_rate": float(accepted.mean()),
            "simulation_saving_rate": float(1 - accepted.mean()),
            "accepted_mae": float(m_test["mae"][accepted].mean()),
            "accepted_violation_rate": float(v_test[accepted].mean()),
            "accepted_violation_ci95": bootstrap_mean_ci(v_test[accepted].astype(float), seed=args.seed),
        }
    rng = np.random.default_rng(args.seed)
    target_acc = ablation["combined"]["accept_rate"]
    random_runs = []
    for _ in range(5):
        score = rng.random(len(risks_test["combined"]))
        accepted = score <= np.quantile(score, target_acc)
        random_runs.append(float(v_test[accepted].mean()))
    ablation["random_gate_matched"] = {
        "accept_rate": target_acc,
        "accepted_violation_rate_mean": float(np.mean(random_runs)),
        "accepted_violation_rate_std": float(np.std(random_runs)),
    }
    (out / "gate_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    # Conformal and AUROC
    conf_err = np.abs(pred["conf"] - truth_conf)[mask_conf > 0]
    test_err_valid = np.abs(pred["test"] - truth_test)[mask_test > 0]
    conformal = {"calibration_set": "val_conf", "calibration_voxels": int(conf_err.size)}
    for alpha in (0.10, 0.05):
        q = float(np.quantile(conf_err, 1 - alpha))
        conformal[f"{int((1-alpha)*100)}pct"] = {
            "abs_residual_quantile_K": q,
            "interval_width_K": 2 * q,
            "test_voxel_coverage": float((test_err_valid <= q).mean()),
            "target_coverage": 1 - alpha,
        }
    (out / "conformal.json").write_text(json.dumps(conformal, indent=2), encoding="utf-8")

    risk = risks_test["combined"]
    y = v_test.astype(int)
    auroc, auroc_ci = float(roc_auc_score(y, risk)), bootstrap_auroc_ci(risk, y, n=500, seed=args.seed)
    rc = []
    for cov in np.arange(0.05, 1.01, 0.05):
        k = max(1, int(round(cov * len(risk))))
        accepted = risk <= np.sort(risk)[k - 1]
        rc.append({"coverage": float(accepted.mean()),
                   "accepted_violation_rate": float(v_test[accepted].mean()),
                   "accepted_mae": float(m_test["mae"][accepted].mean())})
    (out / "risk_coverage.json").write_text(json.dumps({
        "failure_auroc": auroc, "failure_auroc_ci95": auroc_ci, "curve": rc}, indent=2), encoding="utf-8")

    # Budget curves using primary model predictions
    budgets = [0.01, 0.02, 0.05, 0.10, 0.20]
    budget_results = {}
    for budget in budgets:
        n = max(1, int(len(test_cases) * budget))
        risk_idx = np.argsort(-risk)[:n]
        strategy_results = {}
        for strategy in ("random", "risk", "mixed"):
            runs = []
            for _ in range(5 if strategy in ("random", "mixed") else 1):
                if strategy == "random":
                    idx = rng.choice(len(test_cases), n, replace=False)
                elif strategy == "risk":
                    idx = risk_idx
                else:
                    idx = np.unique(np.r_[risk_idx[: n // 2],
                                          rng.choice(len(test_cases), n - n // 2, replace=False)])
                corrected = correct_residual(pred["test"], truth_test, mask_test, idx, "field_median")
                m_corr = sample_metrics(corrected, truth_test, mask_test)
                runs.append({"query_count": int(len(idx)),
                             "MAE": float(m_corr["mae"].mean()),
                             "ETmax": float(m_corr["etmax"].mean()),
                             "Top50": float(m_corr["top50"].mean())})
            strategy_results[strategy] = {
                "runs": runs,
                "MAE_mean": float(np.mean([r["MAE"] for r in runs])),
                "MAE_std": float(np.std([r["MAE"] for r in runs])) if len(runs) > 1 else 0.0,
                "ETmax_mean": float(np.mean([r["ETmax"] for r in runs])),
                "Top50_mean": float(np.mean([r["Top50"] for r in runs])),
            }
        budget_results[f"{int(budget*100)}pct"] = strategy_results
    (out / "budget_curve.json").write_text(json.dumps(budget_results, indent=2), encoding="utf-8")

    # Feedback ablation at 10% mixed budget
    n = max(1, int(len(test_cases) * 0.10))
    mixed_idx = np.unique(np.r_[np.argsort(-risk)[: n // 2],
                                rng.choice(len(test_cases), n - n // 2, replace=False)])
    feedback = {}
    for method in ("none", "scalar_mean", "scalar_median", "field_mean", "field_median", "field_huber"):
        corrected = correct_residual(pred["test"], truth_test, mask_test, mixed_idx, method)
        m_corr = sample_metrics(corrected, truth_test, mask_test)
        feedback[method] = {
            "MAE": float(m_corr["mae"].mean()),
            "RMSE": float(m_corr["rmse"].mean()),
            "ETmax": float(m_corr["etmax"].mean()),
            "Top50": float(m_corr["top50"].mean()),
            "P95_MAE": float(np.quantile(m_corr["mae"], 0.95)),
        }
    (out / "feedback_ablation.json").write_text(json.dumps(feedback, indent=2), encoding="utf-8")

    # Figures
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for strategy, color in (("random", "#64748B"), ("risk", "#D1495B"), ("mixed", "#F4A261")):
        xs = [int(k.replace("pct", "")) for k in budget_results]
        ys = [budget_results[k][strategy]["MAE_mean"] for k in budget_results]
        es = [budget_results[k][strategy]["MAE_std"] for k in budget_results]
        ax.errorbar(xs, ys, yerr=es, marker="o", label=strategy, color=color, capsize=3)
    ax.axhline(m_test["mae"].mean(), ls="--", color="#333", label="No feedback")
    ax.set_xlabel("Query budget (%)"); ax.set_ylabel("Test MAE (K)")
    ax.set_title("Model C Selective Simulation Budget"); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(out / "budget_curve.png", dpi=170); plt.close(fig)

    methods = list(feedback)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(methods, [feedback[m]["MAE"] for m in methods], color="#00A896")
    ax.axhline(m_test["mae"].mean(), ls="--", color="#333", label="No feedback")
    ax.set_ylabel("Test MAE (K)"); ax.set_title("Model C Feedback Ablation")
    ax.grid(axis="y", alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(out / "feedback_ablation.png", dpi=170); plt.close(fig)

    summary = {
        "primary_model": "Model C (seed 0)",
        "checkpoint": str(args.checkpoint),
        "test_all": aggregate(m_test),
        "test_violation_rate": float(v_test.mean()),
        "failure_auroc": auroc,
        "failure_auroc_ci95": auroc_ci,
        "conformal": conformal,
        "gate_ablation": ablation,
        "budget_curve": budget_results,
        "feedback_ablation": feedback,
        "notes": [
            "This recomputes phase-2 metrics using Model C (seed 0) as the primary model.",
            "Feedback uses queried test labels and is reported separately from zero-label gating.",
        ],
    }
    (out / "day2_summary_model_c.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-violation", type=float, default=0.05)
    p.add_argument("--ood-train-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
