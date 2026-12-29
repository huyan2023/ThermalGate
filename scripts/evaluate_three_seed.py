"""Evaluate the three-seed fine-tuning ensemble on S1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset

from build_s1_thermalgate import (aggregate, extract_features, fit_ood, mask_array,
                                  ood_distance, predict_tta, sample_metrics, truth_array, violation)
from day1_s1_thermalgate import component_risks, split_val_by_case
from day2_s1_thermalgate import bootstrap_auroc_ci, bootstrap_mean_ci, target_threshold
from train_s1_3dunet import S1Dataset, UNet3D


def load_model(path, device):
    m = UNet3D(in_channels=13, base_channels=16)
    s = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(s.get("model", s))
    return m.to(device).eval()


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.data_root / "dataset_meta.json").read_text())
    stats = meta["global_stats"]
    cases = list(meta["cases"])
    train_ds = S1Dataset(args.data_root, cases, "train", 64, 4, True, "case")
    val_ds = S1Dataset(args.data_root, cases, "val", 64, 4, True, "case")
    test_ds = S1Dataset(args.data_root, cases, "test", 64, 4, True, "case")
    gate_idx, conf_idx = split_val_by_case(val_ds.records, cases, args.seed)
    gate_ds = Subset(val_ds, gate_idx.tolist())
    conf_ds = Subset(val_ds, conf_idx.tolist())

    train_feats, _ = extract_features(train_ds, args.ood_train_samples, args.seed)
    val_feats, val_cases = extract_features(val_ds)
    test_feats, test_cases = extract_features(test_ds)
    ood = fit_ood(train_feats)
    ood_val = ood_distance(val_feats, ood)
    ood_test = ood_distance(test_feats, ood)

    models = [load_model(p, args.device) for p in args.checkpoints]
    preds = {k: [] for k in ("gate", "conf", "test")}
    tta_stds = {k: [] for k in ("gate", "conf", "test")}
    mean_tta = {}
    for split, ds in (("gate", gate_ds), ("conf", conf_ds), ("test", test_ds)):
        for m in models:
            p, s = predict_tta(m, ds, args.device, args.batch_size, stats)
            preds[split].append(p)
            tta_stds[split].append(s)
        preds[split] = np.mean(preds[split], axis=0)
        mean_tta[split] = np.mean(np.stack(tta_stds[split], axis=0), axis=0)

    truth_gate, truth_conf, truth_test = truth_array(gate_ds, stats), truth_array(conf_ds, stats), truth_array(test_ds, stats)
    mask_gate, mask_conf, mask_test = mask_array(gate_ds), mask_array(conf_ds), mask_array(test_ds)
    m_gate = sample_metrics(preds["gate"], truth_gate, mask_gate)
    m_conf = sample_metrics(preds["conf"], truth_conf, mask_conf)
    m_test = sample_metrics(preds["test"], truth_test, mask_test)
    v_gate, v_conf, v_test = violation(m_gate), violation(m_conf), violation(m_test)

    ref = {
        "ood": ood_val[gate_idx],
        "std": mean_tta["gate"].reshape(mean_tta["gate"].shape[0], -1).mean(1),
        "pred_max": preds["gate"].reshape(preds["gate"].shape[0], -1).max(1),
        "conc": val_feats[gate_idx, 6],
    }
    risks_gate, _ = component_risks(ood_val[gate_idx], mean_tta["gate"], preds["gate"], val_feats[gate_idx], ref)
    risks_conf, _ = component_risks(ood_val[conf_idx], mean_tta["conf"], preds["conf"], val_feats[conf_idx], ref)
    risks_test, raw_test = component_risks(ood_test, mean_tta["test"], preds["test"], test_feats, ref)

    ablation = {}
    for name, r_cal in risks_gate.items():
        r_test = risks_test[name]
        thr = target_threshold(r_cal, v_gate, args.max_violation)
        acc = r_test <= thr
        ablation[name] = {
            "threshold": thr,
            "accept_rate": float(acc.mean()),
            "simulation_saving_rate": float(1 - acc.mean()),
            "accepted_mae": float(m_test["mae"][acc].mean()),
            "accepted_violation_rate": float(v_test[acc].mean()),
            "accepted_violation_ci95": bootstrap_mean_ci(v_test[acc].astype(float), seed=args.seed),
        }
    rng = np.random.default_rng(args.seed)
    target_acc = ablation["combined"]["accept_rate"]
    rr = []
    for _ in range(5):
        score = rng.random(len(risks_test["combined"]))
        acc = score <= np.quantile(score, target_acc)
        rr.append(float(v_test[acc].mean()))
    ablation["random_gate_matched"] = {
        "accept_rate": target_acc,
        "accepted_violation_rate_mean": float(np.mean(rr)),
        "accepted_violation_rate_std": float(np.std(rr)),
    }
    (out / "gate_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    conf_err = np.abs(preds["conf"] - truth_conf)[mask_conf > 0]
    test_err = np.abs(preds["test"] - truth_test)[mask_test > 0]
    conformal = {"calibration_set": "val_conf", "calibration_voxels": int(conf_err.size)}
    for alpha in (0.10, 0.05):
        q = float(np.quantile(conf_err, 1 - alpha))
        conformal[f"{int((1-alpha)*100)}pct"] = {
            "abs_residual_quantile_K": q,
            "interval_width_K": 2 * q,
            "test_voxel_coverage": float((test_err <= q).mean()),
            "target_coverage": 1 - alpha,
        }
    (out / "conformal.json").write_text(json.dumps(conformal, indent=2), encoding="utf-8")

    risk = risks_test["combined"]
    y = v_test.astype(int)
    auroc = float(roc_auc_score(y, risk))
    auroc_ci = bootstrap_auroc_ci(risk, y, n=500, seed=args.seed)
    rc = []
    for cov in np.arange(0.05, 1.01, 0.05):
        k = max(1, int(round(cov * len(risk))))
        acc = risk <= np.sort(risk)[k - 1]
        rc.append({"coverage": float(acc.mean()), "accepted_violation_rate": float(v_test[acc].mean()),
                   "accepted_mae": float(m_test["mae"][acc].mean())})
    (out / "risk_coverage.json").write_text(json.dumps({"failure_auroc": auroc, "failure_auroc_ci95": auroc_ci, "curve": rc}, indent=2), encoding="utf-8")

    per_case = {}
    for case in cases:
        idx = test_cases == case
        if not idx.any():
            continue
        acc = risk[idx] <= ablation["combined"]["threshold"]
        per_case[case] = {
            "n": int(idx.sum()),
            "accept_rate": float(acc.mean()),
            "simulation_saving_rate": float(1 - acc.mean()),
            "accepted_mae": float(m_test["mae"][idx][acc].mean()) if acc.any() else None,
            "accepted_violation_rate": float(v_test[idx][acc].mean()) if acc.any() else None,
            "overall_violation_rate": float(v_test[idx].mean()),
            "overall_mae": float(m_test["mae"][idx].mean()),
        }
    (out / "per_case_gate.json").write_text(json.dumps(per_case, indent=2), encoding="utf-8")

    summary = {
        "ensemble_members": [str(p) for p in args.checkpoints],
        "test_all": aggregate(m_test),
        "test_violation_rate": float(v_test.mean()),
        "failure_auroc": auroc,
        "failure_auroc_ci95": auroc_ci,
        "conformal": conformal,
        "gate_ablation": ablation,
        "per_case_gate": per_case,
    }
    (out / "three_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoints", nargs=3, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-violation", type=float, default=0.05)
    p.add_argument("--ood-train-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
