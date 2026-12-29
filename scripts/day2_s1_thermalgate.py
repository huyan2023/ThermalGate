"""Day 2: checkpoint ensemble, budget curves, and feedback ablation for S1 ThermalGate."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from build_s1_thermalgate import (aggregate, extract_features, fit_ood, mask_array,
                                  ood_distance, predict_tta, sample_metrics,
                                  truth_array, violation, zscore)
from day1_s1_thermalgate import split_val_by_case
from train_s1_3dunet import S1Dataset, UNet3D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def load_model(path, device):
    model = UNet3D(in_channels=13, base_channels=16)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    return model.to(device).eval()


def component_risks(ood, std, pred, feats, ref):
    std_mean = std.reshape(std.shape[0], -1).mean(1)
    pred_max = pred.reshape(pred.shape[0], -1).max(1)
    conc = feats[:, 6]
    zo = zscore(ood, ref["ood"])
    zs = zscore(std_mean, ref["std"])
    zp = zscore(pred_max, ref["pred_max"])
    zc = zscore(conc, ref["conc"])
    phys = 0.5 * zp + 0.5 * zc
    return {
        "ood_only": zo,
        "ensemble_std_only": zs,
        "physics_only": phys,
        "combined": zo + zs + phys,
    }, {"ood": ood, "std_mean": std_mean, "pred_max": pred_max, "conc": conc}


def target_threshold(risk_cal, viol_cal, max_viol=0.05):
    order = np.argsort(risk_cal)
    cum = np.cumsum(viol_cal[order]) / np.arange(1, len(viol_cal) + 1)
    valid = np.where(cum <= max_viol)[0]
    n = int(valid[-1]) + 1 if len(valid) else 1
    return float(np.sort(risk_cal)[n - 1])


def bootstrap_mean_ci(values, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    if len(values) == 0:
        return [None, None]
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def bootstrap_auroc_ci(risk, y, n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    vals = []
    for i in idx:
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], risk[i]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def correct_residual(pred_test, truth_test, mask_test, idx, method):
    corrected = pred_test.copy()
    if method == "none":
        return corrected
    residual = truth_test[idx] - pred_test[idx]
    if method in ("scalar_mean", "scalar_median"):
        valid_res = []
        for i, j in enumerate(idx):
            valid = mask_test[j] > 0
            valid_res.append(residual[i][valid])
        all_res = np.concatenate(valid_res)
        value = float(np.mean(all_res)) if method == "scalar_mean" else float(np.median(all_res))
        corrected -= value
        return corrected
    if method in ("field_mean", "field_median"):
        pooled = np.full_like(pred_test, np.nan)
        for i, j in enumerate(idx):
            valid = mask_test[j] > 0
            pooled[j][valid] = residual[i][valid]
        if method == "field_mean":
            field = np.nanmean(pooled[idx], axis=0)
        else:
            field = np.nanmedian(pooled[idx], axis=0)
        field = np.nan_to_num(field)
        corrected += field * (mask_test > 0)
        return corrected
    if method == "field_huber":
        delta = 1.5
        weighted = np.full_like(pred_test, np.nan)
        weights = np.full_like(pred_test, np.nan)
        for i, j in enumerate(idx):
            valid = mask_test[j] > 0
            r = residual[i][valid]
            w = np.ones_like(r)
            w[np.abs(r) > delta] = delta / np.abs(r)[np.abs(r) > delta]
            weighted[j][valid] = r * w
            weights[j][valid] = w
        num = np.nansum(weighted[idx], axis=0)
        den = np.nansum(weights[idx], axis=0)
        field = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-8)
        corrected += field * (mask_test > 0)
        return corrected
    raise ValueError(method)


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

    models = {}
    for name, path in [("baseline", args.baseline_checkpoint), ("model_b", args.model_b_checkpoint)]:
        models[name] = load_model(path, args.device)

    preds = {k: {} for k in models}
    stds = {k: {} for k in models}
    for split, ds in (("gate", gate_ds), ("conf", conf_ds), ("test", test_ds)):
        for name, model in models.items():
            preds[name][split], stds[name][split] = predict_tta(
                model, ds, args.device, args.batch_size, stats)

    pred_base_test = preds["baseline"]["test"]
    pred_model_b_test = preds["model_b"]["test"]
    pred_ens_test = 0.5 * (pred_base_test + pred_model_b_test)
    std_ens_test = np.sqrt(
        0.5 * (preds["baseline"]["test"] - pred_ens_test) ** 2
        + 0.5 * (preds["model_b"]["test"] - pred_ens_test) ** 2
    )

    pred_base_gate = preds["baseline"]["gate"]
    pred_model_b_gate = preds["model_b"]["gate"]
    pred_ens_gate = 0.5 * (pred_base_gate + pred_model_b_gate)
    std_ens_gate = np.sqrt(
        0.5 * (pred_base_gate - pred_ens_gate) ** 2
        + 0.5 * (pred_model_b_gate - pred_ens_gate) ** 2
    )

    pred_base_conf = preds["baseline"]["conf"]
    pred_model_b_conf = preds["model_b"]["conf"]
    pred_ens_conf = 0.5 * (pred_base_conf + pred_model_b_conf)
    std_ens_conf = np.sqrt(
        0.5 * (pred_base_conf - pred_ens_conf) ** 2
        + 0.5 * (pred_model_b_conf - pred_ens_conf) ** 2
    )

    truth_gate = truth_array(gate_ds, stats)
    truth_conf = truth_array(conf_ds, stats)
    truth_test = truth_array(test_ds, stats)
    mask_gate = mask_array(gate_ds)
    mask_conf = mask_array(conf_ds)
    mask_test = mask_array(test_ds)

    m_base = sample_metrics(pred_base_test, truth_test, mask_test)
    m_model_b = sample_metrics(pred_model_b_test, truth_test, mask_test)
    m_ens = sample_metrics(pred_ens_test, truth_test, mask_test)
    v_base, v_model_b, v_ens = violation(m_base), violation(m_model_b), violation(m_ens)
    v_gate_ens = violation(sample_metrics(pred_ens_gate, truth_gate, mask_gate))
    v_conf_ens = violation(sample_metrics(pred_ens_conf, truth_conf, mask_conf))

    ref = {
        "ood": ood_val[gate_idx],
        "std": std_ens_gate.reshape(std_ens_gate.shape[0], -1).mean(1),
        "pred_max": pred_ens_gate.reshape(pred_ens_gate.shape[0], -1).max(1),
        "conc": val_feats[gate_idx, 6],
    }
    risks_gate, raw_gate = component_risks(
        ood_val[gate_idx], std_ens_gate, pred_ens_gate, val_feats[gate_idx], ref)
    risks_conf, raw_conf = component_risks(
        ood_val[conf_idx], std_ens_conf, pred_ens_conf, val_feats[conf_idx], ref)
    risks_test, raw_test = component_risks(
        ood_test, std_ens_test, pred_ens_test, test_feats, ref)

    single_refs = {}
    single_risks_test = {}
    for name in ("baseline", "model_b"):
        single_refs[name] = {
            "ood": ood_val[gate_idx],
            "std": stds[name]["gate"].reshape(stds[name]["gate"].shape[0], -1).mean(1),
            "pred_max": preds[name]["gate"].reshape(preds[name]["gate"].shape[0], -1).max(1),
            "conc": val_feats[gate_idx, 6],
        }
        single_risks_test[name], _ = component_risks(
            ood_test, stds[name]["test"], preds[name]["test"], test_feats, single_refs[name])

    # Save per-sample ensemble results
    data = {
        "test_case": test_cases,
        "test_mae": m_ens["mae"], "test_rmse": m_ens["rmse"],
        "test_maxae": m_ens["maxae"], "test_etmax": m_ens["etmax"],
        "test_top50": m_ens["top50"], "test_violation": v_ens.astype(np.int8),
    }
    for k, v in risks_test.items():
        data[f"test_risk_{k}"] = v
    for k, v in raw_test.items():
        data[f"test_{k}"] = v
    np.savez_compressed(out / "ensemble_per_sample.npz", **data)

    # Ensemble comparison
    ensemble_comparison = {}
    for name, metrics, viol in (("baseline", m_base, v_base), ("model_b", m_model_b, v_model_b),
                                ("ensemble", m_ens, v_ens)):
        risk = risks_test["combined"] if name == "ensemble" else single_risks_test[name]["combined"]
        y = viol.astype(int)
        ensemble_comparison[name] = {
            "MAE": float(metrics["mae"].mean()),
            "RMSE": float(metrics["rmse"].mean()),
            "MaxAE": float(metrics["maxae"].max()),
            "ETmax": float(metrics["etmax"].mean()),
            "Top50": float(metrics["top50"].mean()),
            "P95_MAE": float(np.quantile(metrics["mae"], 0.95)),
            "violation_rate": float(viol.mean()),
            "failure_auroc": float(roc_auc_score(y, risk)) if len(np.unique(y)) > 1 else None,
        }
    (out / "ensemble_comparison.json").write_text(json.dumps(ensemble_comparison, indent=2), encoding="utf-8")

    # Gate ablation
    ablation = {}
    for name, r_cal in risks_gate.items():
        r_test = risks_test[name]
        thr = target_threshold(r_cal, v_gate_ens, args.max_violation)
        accepted = r_test <= thr
        ablation[name] = {
            "threshold": thr,
            "accept_rate": float(accepted.mean()),
            "simulation_saving_rate": float(1 - accepted.mean()),
            "accepted_mae": float(m_ens["mae"][accepted].mean()),
            "accepted_violation_rate": float(v_ens[accepted].mean()),
            "accepted_violation_ci95": bootstrap_mean_ci(v_ens[accepted].astype(float), seed=args.seed),
        }
    rng = np.random.default_rng(args.seed)
    target_acc = ablation["combined"]["accept_rate"]
    random_runs = []
    for _ in range(5):
        score = rng.random(len(risk))
        thr = np.quantile(score, target_acc)
        accepted = score <= thr
        random_runs.append(float(v_ens[accepted].mean()))
    ablation["random_gate_matched"] = {
        "accept_rate": target_acc,
        "accepted_violation_rate_mean": float(np.mean(random_runs)),
        "accepted_violation_rate_std": float(np.std(random_runs)),
    }
    (out / "gate_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    # Conformal with ensemble
    conf_err = np.abs(pred_ens_conf - truth_conf)[mask_conf > 0]
    test_err_valid = np.abs(pred_ens_test - truth_test)[mask_test > 0]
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

    # Budget curves
    budgets = [0.01, 0.02, 0.05, 0.10, 0.20]
    budget_results = {}
    risk = risks_test["combined"]
    for budget in budgets:
        n = max(1, int(len(test_cases) * budget))
        risk_idx = np.argsort(-risk)[:n]
        strategy_results = {}
        for strategy in ("random", "risk", "mixed"):
            runs = []
            for repeat in range(5 if strategy in ("random", "mixed") else 1):
                if strategy == "random":
                    idx = rng.choice(len(test_cases), n, replace=False)
                elif strategy == "risk":
                    idx = risk_idx
                else:
                    idx = np.unique(np.r_[risk_idx[: n // 2],
                                          rng.choice(len(test_cases), n - n // 2, replace=False)])
                corrected = correct_residual(pred_ens_test, truth_test, mask_test, idx, "field_median")
                m_corr = sample_metrics(corrected, truth_test, mask_test)
                runs.append({
                    "query_count": int(len(idx)),
                    "MAE": float(m_corr["mae"].mean()),
                    "ETmax": float(m_corr["etmax"].mean()),
                    "Top50": float(m_corr["top50"].mean()),
                })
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
        corrected = correct_residual(pred_ens_test, truth_test, mask_test, mixed_idx, method)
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
    ax.axhline(m_ens["mae"].mean(), ls="--", color="#333", label="No feedback")
    ax.set_xlabel("Query budget (%)"); ax.set_ylabel("Test MAE (K)")
    ax.set_title("Selective simulation budget curve"); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(out / "budget_curve.png", dpi=170); plt.close(fig)

    methods = list(feedback)
    vals = [feedback[m]["MAE"] for m in methods]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(methods, vals, color="#00A896")
    ax.axhline(m_ens["mae"].mean(), ls="--", color="#333", label="No feedback")
    ax.set_ylabel("Test MAE (K)"); ax.set_title("Feedback ablation")
    ax.grid(axis="y", alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(out / "feedback_ablation.png", dpi=170); plt.close(fig)

    names = list(ensemble_comparison)
    maes = [ensemble_comparison[n]["MAE"] for n in names]
    aurocs = [ensemble_comparison[n]["failure_auroc"] or 0 for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(np.arange(len(names)) - .18, maes, .36, label="MAE", color="#5B8FF9")
    ax2 = ax.twinx()
    ax2.bar(np.arange(len(names)) + .18, aurocs, .36, label="AUROC", color="#F6BD16")
    ax.set_xticks(np.arange(len(names)), names); ax.set_ylabel("MAE (K)")
    ax2.set_ylabel("AUROC"); ax.grid(axis="y", alpha=.2)
    ax.set_title("Single-model vs checkpoint ensemble")
    fig.tight_layout(); fig.savefig(out / "ensemble_comparison.png", dpi=170); plt.close(fig)

    summary = {
        "checkpoints": {"baseline": str(args.baseline_checkpoint), "model_b": str(args.model_b_checkpoint)},
        "ensemble": "equal-weight checkpoint ensemble (baseline + Model B)",
        "test_all_ensemble": aggregate(m_ens),
        "test_violation_rate_ensemble": float(v_ens.mean()),
        "ensemble_comparison": ensemble_comparison,
        "gate_ablation": ablation,
        "conformal": conformal,
        "budget_curve": budget_results,
        "feedback_ablation": feedback,
        "notes": [
            "Only two local checkpoints were available; this is a checkpoint ensemble, not a strict 3-seed ensemble.",
            "Feedback uses queried test labels and is reported separately from zero-label gating.",
        ],
    }
    (out / "day2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--baseline-checkpoint", type=Path, required=True)
    p.add_argument("--model-b-checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-violation", type=float, default=0.05)
    p.add_argument("--ood-train-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
