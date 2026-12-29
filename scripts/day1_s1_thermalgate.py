"""Day 1 protocol, calibration, and statistical analysis for S1 ThermalGate."""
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
from train_s1_3dunet import S1Dataset, UNet3D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def split_val_by_case(records, cases, seed=0):
    rng = np.random.default_rng(seed)
    case_arr = np.array([r[0] for r in records])
    gate_idx, conf_idx = [], []
    for case in cases:
        idx = np.flatnonzero(case_arr == case)
        rng.shuffle(idx)
        mid = len(idx) // 2
        gate_idx.extend(idx[:mid].tolist())
        conf_idx.extend(idx[mid:].tolist())
    return np.sort(gate_idx), np.sort(conf_idx)


def component_risks(ood, std, pred, feats, ref, include_raw=True):
    std_mean = std.reshape(std.shape[0], -1).mean(1)
    pred_max = pred.reshape(pred.shape[0], -1).max(1)
    conc = feats[:, 6]
    zo = zscore(ood, ref["ood"])
    zs = zscore(std_mean, ref["std"])
    zp = zscore(pred_max, ref["pred_max"])
    zc = zscore(conc, ref["conc"])
    phys = 0.5 * zp + 0.5 * zc
    risks = {"ood_only": zo, "tta_only": zs, "physics_only": phys, "combined": zo + zs + phys}
    raw = {"ood": ood, "std_mean": std_mean, "pred_max": pred_max, "conc": conc}
    return (risks, raw) if include_raw else risks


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


def save_per_sample(store, prefix, cases, metrics, risks, raw):
    data = {
        f"{prefix}_case": np.array(cases),
        f"{prefix}_mae": metrics["mae"],
        f"{prefix}_rmse": metrics["rmse"],
        f"{prefix}_maxae": metrics["maxae"],
        f"{prefix}_etmax": metrics["etmax"],
        f"{prefix}_top50": metrics["top50"],
        f"{prefix}_violation": violation(metrics).astype(np.int8),
    }
    for k, v in risks.items():
        data[f"{prefix}_risk_{k}"] = v
    for k, v in raw.items():
        data[f"{prefix}_{k}"] = v
    store.update(data)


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

    model = UNet3D(in_channels=13, base_channels=16)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model.to(args.device).eval()

    pred_gate, std_gate = predict_tta(model, gate_ds, args.device, args.batch_size, stats)
    pred_conf, std_conf = predict_tta(model, conf_ds, args.device, args.batch_size, stats)
    pred_test, std_test = predict_tta(model, test_ds, args.device, args.batch_size, stats)
    truth_gate = truth_array(gate_ds, stats)
    truth_conf = truth_array(conf_ds, stats)
    truth_test = truth_array(test_ds, stats)
    mask_gate = mask_array(gate_ds)
    mask_conf = mask_array(conf_ds)
    mask_test = mask_array(test_ds)

    m_gate = sample_metrics(pred_gate, truth_gate, mask_gate)
    m_conf = sample_metrics(pred_conf, truth_conf, mask_conf)
    m_test = sample_metrics(pred_test, truth_test, mask_test)
    v_gate, v_conf, v_test = violation(m_gate), violation(m_conf), violation(m_test)

    ref = {
        "ood": ood_val[gate_idx],
        "std": std_gate.reshape(std_gate.shape[0], -1).mean(1),
        "pred_max": pred_gate.reshape(pred_gate.shape[0], -1).max(1),
        "conc": val_feats[gate_idx, 6],
    }
    risks_gate, raw_gate = component_risks(ood_val[gate_idx], std_gate, pred_gate, val_feats[gate_idx], ref)
    risks_conf, raw_conf = component_risks(ood_val[conf_idx], std_conf, pred_conf, val_feats[conf_idx], ref)
    risks_test, raw_test = component_risks(ood_test, std_test, pred_test, test_feats, ref)

    store = {}
    save_per_sample(store, "gate", val_cases[gate_idx], m_gate, risks_gate, raw_gate)
    save_per_sample(store, "conf", val_cases[conf_idx], m_conf, risks_conf, raw_conf)
    save_per_sample(store, "test", test_cases, m_test, risks_test, raw_test)
    np.savez_compressed(out / "thermalgate_per_sample.npz", **store)

    protocol = {
        "schema_version": "s1-3d-v1",
        "evaluation_unit": "sample",
        "valid_layer_mask": True,
        "metrics": ["MAE", "RMSE", "MaxAE", "P95_MAE", "ETmax", "Top50"],
        "violation": {
            "primary": "MAE > 1.0 K OR ETmax > 1.0 K",
            "sensitivity_thresholds": [0.5, 1.0, 2.0],
            "report_components_separately": True,
            "maxae_as_diagnostic_only": True,
        },
        "splits": {
            "train": "model training and OOD feature fitting",
            "val_gate": "risk normalization and gate threshold calibration",
            "val_conf": "conformal calibration",
            "test": "final evaluation only; no tuning",
            "sizes": {"train": len(train_ds), "val_gate": len(gate_ds),
                      "val_conf": len(conf_ds), "test": len(test_ds)},
        },
        "gate": {
            "risk": "z(ood)+z(tta_std)+0.5*z(pred_max)+0.5*z(power_concentration)",
            "primary_operating_point": "target violation <= 0.05 on val_gate",
            "secondary_operating_points": [0.9, 0.7, 0.5],
        },
        "statistical_reporting": {"bootstrap": 1000, "confidence_level": 0.95},
        "selective_simulation": {
            "budgets": [0.01, 0.02, 0.05, 0.10, 0.20],
            "strategies": ["random", "risk", "mixed"],
            "random_repeats": 5,
            "uses_test_labels_after_query": True,
            "report_separately_from_zero_label_gate": True,
        },
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    # Conformal prediction using val_conf only
    conf_err = np.abs(pred_conf - truth_conf)[mask_conf > 0]
    test_err_valid = np.abs(pred_test - truth_test)[mask_test > 0]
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

    # Risk-coverage and failure AUROC
    y_test = v_test.astype(int)
    risk = risks_test["combined"]
    auroc = float(roc_auc_score(y_test, risk))
    auroc_ci = bootstrap_auroc_ci(risk, y_test, n=500, seed=args.seed)
    rc = []
    for cov in np.arange(0.05, 1.01, 0.05):
        k = max(1, int(round(cov * len(risk))))
        accepted = risk <= np.sort(risk)[k - 1]
        rc.append({
            "coverage": float(accepted.mean()),
            "accepted_violation_rate": float(v_test[accepted].mean()),
            "accepted_mae": float(m_test["mae"][accepted].mean()),
            "accepted_etmax": float(m_test["etmax"][accepted].mean()),
            "accepted_top50": float(m_test["top50"][accepted].mean()),
        })
    risk_coverage = {
        "failure_definition": "MAE > 1.0 K OR ETmax > 1.0 K",
        "failure_auroc": auroc,
        "failure_auroc_ci95": auroc_ci,
        "threshold_sensitivity": {},
        "curve": rc,
    }
    for thr in (0.5, 1.0, 2.0):
        y = ((m_test["mae"] > thr) | (m_test["etmax"] > thr)).astype(int)
        risk_coverage["threshold_sensitivity"][f"{thr}K"] = {
            "violation_rate": float(y.mean()),
            "auroc": float(roc_auc_score(y, risk)) if len(np.unique(y)) > 1 else None,
        }
    (out / "risk_coverage.json").write_text(json.dumps(risk_coverage, indent=2), encoding="utf-8")

    # Gate ablation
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
        score = rng.random(len(risk))
        thr = np.quantile(score, target_acc)
        accepted = score <= thr
        random_runs.append(float(v_test[accepted].mean()))
    ablation["random_gate_matched"] = {
        "accept_rate": target_acc,
        "accepted_violation_rate_mean": float(np.mean(random_runs)),
        "accepted_violation_rate_std": float(np.std(random_runs)),
    }
    (out / "gate_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    # Per-case gate results under combined target threshold
    thr = ablation["combined"]["threshold"]
    accepted_all = risk <= thr
    per_case_gate = {}
    for case in cases:
        idx = test_cases == case
        if not idx.any():
            continue
        acc = accepted_all[idx]
        per_case_gate[case] = {
            "n": int(idx.sum()),
            "accept_rate": float(acc.mean()),
            "simulation_saving_rate": float(1 - acc.mean()),
            "accepted_mae": float(m_test["mae"][idx][acc].mean()) if acc.any() else None,
            "accepted_violation_rate": float(v_test[idx][acc].mean()) if acc.any() else None,
            "overall_violation_rate": float(v_test[idx].mean()),
            "overall_mae": float(m_test["mae"][idx].mean()),
        }
    (out / "per_case_gate.json").write_text(json.dumps(per_case_gate, indent=2), encoding="utf-8")

    # Latency and cost
    timing = {}
    for bs in (1, 8, 32):
        loader = DataLoader(Subset(test_ds, list(range(min(64, len(test_ds))))), batch_size=bs, shuffle=False)
        t0 = time.time()
        with torch.no_grad():
            for xb, _ in loader:
                _ = model(xb.to(args.device))
        dt = time.time() - t0
        timing[f"model_inference_bs{bs}"] = dt / min(64, len(test_ds))
    t0 = time.time()
    _ = extract_features(test_ds, 64, args.seed)
    timing["feature_extraction_per_sample"] = (time.time() - t0) / 64
    timing["gate_total_per_sample_approx"] = timing["model_inference_bs8"] * 2 + timing["feature_extraction_per_sample"]
    timing["target_gate_saved_simulations"] = int((~accepted_all).sum())
    timing["assumed_high_fidelity_cost_seconds"] = 300
    timing["estimated_saved_simulation_hours"] = ((~accepted_all).sum() * 300) / 3600
    (out / "latency_cost.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")

    # Figures
    cov = np.array([r["coverage"] for r in rc])
    viol = np.array([r["accepted_violation_rate"] for r in rc])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(cov, viol, marker="o", color="#D1495B", label="Accepted violation")
    ax.axhline(args.max_violation, ls="--", color="#777", label="5% target")
    ax.set_xlabel("Coverage / Accept rate"); ax.set_ylabel("Violation rate")
    ax.set_title("Risk-Coverage Curve"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=170); plt.close(fig)

    names = ["ood_only", "tta_only", "physics_only", "combined", "random_gate_matched"]
    vals = [ablation[n]["accepted_violation_rate"] if n != "random_gate_matched"
            else ablation[n]["accepted_violation_rate_mean"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, vals, color=["#5B8FF9", "#61DDAA", "#F6BD16", "#00A896", "#9AA0A6"])
    ax.set_ylabel("Accepted violation rate"); ax.set_title("Gate Ablation")
    ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(out / "gate_ablation.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    levels = ["90pct", "95pct"]
    targets = [conformal["90pct"]["target_coverage"], conformal["95pct"]["target_coverage"]]
    actual = [conformal["90pct"]["test_voxel_coverage"], conformal["95pct"]["test_voxel_coverage"]]
    ax.bar(np.arange(2) - .18, targets, .36, label="Target", color="#5B8FF9")
    ax.bar(np.arange(2) + .18, actual, .36, label="Test coverage", color="#00A896")
    ax.set_xticks(np.arange(2), levels); ax.set_ylim(0, 1.02); ax.legend(); ax.grid(axis="y", alpha=.2)
    ax.set_title("Conformal Coverage"); fig.tight_layout()
    fig.savefig(out / "conformal_coverage.png", dpi=170); plt.close(fig)

    # Failure cases
    low_risk_fail = np.where(v_test & (risk <= np.quantile(risk, 0.75)))[0]
    low_risk_fail = low_risk_fail[np.argsort(-m_test["mae"][low_risk_fail])[:2]]
    high_risk_ok = np.where((~v_test) & (risk >= np.quantile(risk, 0.90)))[0]
    high_risk_ok = high_risk_ok[np.argsort(-risk[high_risk_ok])[:2]]
    selected = np.r_[low_risk_fail, high_risk_ok]
    if len(selected) < 2:
        selected = np.r_[selected, np.argsort(-m_test["mae"])[:2]]
    selected = np.unique(selected)[:4]
    np.savez_compressed(
        out / "failure_cases.npz",
        indices=selected,
        cases=test_cases[selected],
        risk=risk[selected],
        mae=m_test["mae"][selected],
        etmax=m_test["etmax"][selected],
        pred=pred_test[selected].astype(np.float16),
        truth=truth_test[selected].astype(np.float16),
        mask=mask_test[selected].astype(np.int8),
    )
    fig, axes = plt.subplots(len(selected), 4, figsize=(12, 3 * len(selected)), squeeze=False)
    for row, idx in enumerate(selected):
        m = mask_test[idx] > 0
        err = np.abs(pred_test[idx] - truth_test[idx]) * m
        # Use -inf for padded layers so .max(axis=0) ignores them instead of
        # propagating NaN (one all-invalid layer would otherwise blank the map).
        truth_show = np.max(np.where(m, truth_test[idx], -np.inf), axis=0)
        pred_show = np.max(np.where(m, pred_test[idx], -np.inf), axis=0)
        truth_show = np.where(np.isfinite(truth_show), truth_show, 0.0)
        pred_show = np.where(np.isfinite(pred_show), pred_show, 0.0)
        err_show = err.max(axis=0)
        for col, data in enumerate((truth_show, pred_show, err_show)):
            axes[row, col].imshow(data, cmap="magma")
            axes[row, col].axis("off")
        axes[row, 3].axis("off")
        axes[row, 3].text(0, .7, f"{test_cases[idx]}", fontsize=9)
        axes[row, 3].text(0, .45, f"risk={risk[idx]:.2f}", fontsize=9)
        axes[row, 3].text(0, .2, f"MAE={m_test['mae'][idx]:.2f} ETmax={m_test['etmax'][idx]:.2f}", fontsize=9)
    for col, title in enumerate(("Truth max", "Pred max", "Abs error max")):
        axes[0, col].set_title(title)
    fig.tight_layout(); fig.savefig(out / "failure_cases.png", dpi=170); plt.close(fig)

    summary = {
        "checkpoint": str(args.checkpoint),
        "protocol": "protocol.json",
        "test_all": aggregate(m_test),
        "test_violation_rate": float(v_test.mean()),
        "failure_auroc": auroc,
        "failure_auroc_ci95": auroc_ci,
        "conformal": conformal,
        "gate_ablation": ablation,
        "risk_coverage_points": len(rc),
        "per_case_gate": per_case_gate,
        "latency_cost": timing,
    }
    (out / "day1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
