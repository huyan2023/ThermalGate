# Results

This folder summarizes the project outputs. It contains the result discussion
(this README), the result figures (`figures/`), and machine-readable JSON summaries
(`json/`). Raw experiment logs, full-size arrays, and intermediate reports are not
committed.

## 1. 2.5D cross-package: accuracy vs. transfer (OpenTherm S4/S5)

| Model | S4 MAE (K) | S4 ETmax (K) | S5 zero-shot MAE (K) | S5 ETmax (K) | S5 Top50 (K) | Failure AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFF ensemble | 3.9324 | 4.5839 | 24.0634 | 32.4558 | 25.2877 | 0.6880 |
| U-Net x3 | 0.8296 | 0.6335 | **18.4440** | **25.6286** | **19.4241** | **0.9035** |
| U-FNO | **0.7213** | **0.5351** | 27.5360 | 34.4328 | 29.0797 | 0.8547 |

Key analysis (`json/cross_level_diagnosis.json`):

- U-FNO is best within the source distribution (S4) but weaker under zero-shot transfer
  to unseen packages (S5).
- U-FNO's S5 error is dominated by systematic package-level bias, not random noise
  (bias **91.2% of the MSE** in Case 11, 79.9% in Case 15).
- Source/target feature correlations reverse strongly from S4 to S5: log total power vs.
  package height changes from **+0.630 to -0.902**; power maximum vs. width from
  **+0.550 to -0.620**.
- U-FNO's TTA standard deviation is nearly uninformative on S5
  (TTA std vs. MAE Spearman ~0.048).
- Per-case affine calibration with only 10 labeled fields per unseen package reduces
  U-FNO holdout MAE from **27.605 K to 5.321 K** (U-Net: 18.641 K -> 5.061 K).

## 2. 3D S1 model accuracy

Fixed test set: 6,200 samples, valid layers only. Model names are defined in
`../models/README.md`.

| Model | MAE (K) | RMSE (K) | MaxAE (K) | P95 (K) | ETmax (K) | Top50 (K) | Violation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A | 0.4434 | 0.6316 | 19.6931 | 0.7662 | 0.5911 | 0.4632 | 23.94% |
| Model B | 0.2686 | 0.4127 | 17.4550 | 0.4747 | 0.3274 | 0.2780 | 7.55% |
| Model C (seed 0) | 0.2675 | 0.4124 | **16.7812** | 0.4712 | 0.3217 | 0.2719 | **6.95%** |
| **Model C x3 ensemble** | **0.2664** | **0.3847** | 17.1100 | **0.4702** | **0.3109** | **0.2648** | 7.10% |
| Model E (negative) | 0.2680 | 0.4120 | 17.0940 | 0.4728 | 0.3167 | 0.2669 | --- |

Per-case MAE (Model A / Model B / Model C seed 0):

| Case | Model A | Model B | Model C (seed 0) |
|---|---:|---:|---:|---:|
| HS_SC_refine1 | 0.3019 | 0.1252 | 0.1256 |
| HS_SC_refine2 | 0.3165 | 0.1305 | 0.1314 |
| HS_QC_refine1 | 0.6637 | 0.4357 | 0.4328 |
| HS_QC_refine2 | 0.6254 | 0.3631 | 0.3590 |
| HS_OC_refine1 | 0.3814 | 0.2714 | 0.2708 |
| HS_OC_refine2 | 0.3866 | 0.2707 | 0.2703 |
| IND_8C | 0.3351 | 0.2885 | 0.2852 |
| IND_32C | 0.3989 | 0.4004 | 0.4000 |

## 3. ThermalGate: simulation saving at controlled risk

| Gate | Accept | Saving | Accepted MAE | Accepted violation | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Model B combined | 42.24% | 57.76% | 0.1680 K | 3.82% | 0.6405 |
| Model C (seed 0) combined | 42.85% | 57.15% | 0.1708 K | 3.54% | 0.6439 |
| **Model C x3 combined** | **41.65%** | **58.35%** | **0.1648 K** | **3.49%** | **0.6461** |
| Random matched | 41.65% | 58.35% | --- | 7.16% +- 0.40% | --- |

Failure AUROC 95% CI for Model C x3: **[0.6218, 0.6738]**.

### Gate ablation (Model C seed 0, calibrated to a 5% target accepted violation)

| Risk signal | Accept | Saving | Accepted MAE | Accepted violation |
|---|---:|---:|---:|---:|---:|
| OOD only | 60.8% | 39.2% | 0.2189 K | 4.67% |
| TTA only | 0.55% | 99.45% | 0.2617 K | 29.41% |
| Physics only | 90.0% | 10.0% | 0.2683 K | 4.46% |
| Combined | 42.85% | 57.15% | 0.1708 K | 3.54% |
| Random matched | 42.85% | 57.15% | --- | 7.16% +- 0.38% |

### Per-case gate behavior (Model C x3 ensemble)

| Case | n | Accept | Saving | Accepted violation |
|---|---:|---:|---:|---:|---:|
| HS_SC_refine1 | 1000 | 100.0% | 0.0% | 0.0% |
| HS_SC_refine2 | 1000 | 100.0% | 0.0% | 0.1% |
| HS_QC_refine1 | 1000 | 3.4% | 96.6% | 0.0% |
| HS_QC_refine2 | 1000 | 5.3% | 94.7% | 0.0% |
| HS_OC_refine1 | 1000 | 24.4% | 75.6% | **20.5%** |
| HS_OC_refine2 | 1000 | 23.9% | 76.1% | **14.6%** |
| IND_8C | 100 | 12.0% | 88.0% | 33.3% |
| IND_32C | 100 | 0.0% | 100.0% | --- |

### Conformal calibration (Model C x3)

| Target | Residual quantile | Interval width | Test voxel coverage |
|---|---:|---:|---:|---:|
| 90% | 0.6333 K | 1.2665 K | **90.19%** |
| 95% | 0.8540 K | 1.7081 K | **95.04%** |

Voxel-level marginal coverage; not a sample-level signoff guarantee.

## 4. Selective simulation and feedback

Budget curves (Model C seed 0, 5 random repeats):

| Budget | Random MAE | Risk MAE | Mixed MAE |
|---|---:|---:|---:|---:|
| 1% | **0.2626** | 0.2899 | 0.2674 |
| 2% | **0.2614** | 0.2833 | 0.2652 |
| 5% | **0.2604** | 0.2754 | 0.2634 |
| 10% | **0.2600** | 0.2712 | 0.2624 |
| 20% | **0.2599** | 0.2684 | 0.2615 |

Feedback ablation at 10% mixed budget:

| Feedback | MAE | RMSE | ETmax | Top50 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.2677 | 0.3869 | **0.3217** | **0.2719** | 0.4712 |
| scalar mean | 0.2713 | 0.3904 | 0.3320 | 0.2799 | 0.4756 |
| scalar median | 0.2689 | 0.3882 | 0.3259 | 0.2750 | 0.4727 |
| field mean | 0.2710 | 0.3835 | 0.3611 | 0.2903 | 0.4572 |
| field median | **0.2625** | **0.3788** | 0.3609 | 0.2853 | 0.4600 |
| field Huber | 0.2697 | 0.3823 | 0.3529 | 0.2882 | 0.4572 |

Findings: random sampling is best for average-error correction; risk sampling over-selects
difficult cases and is not representative; field-median feedback improves average error
but worsens hotspot error (MAE/ETmax trade-off).

## 5. Latency and cost

| Metric | Value |
|---|---:|---:|
| CPU inference (bs=1) | 0.0621 s |
| CPU inference (bs=8) | 0.0163 s/sample |
| CPU inference (bs=32) | 0.0173 s/sample |
| Feature extraction | 0.0013 s/sample |
| Gate overhead | ~0.0339 s/sample |
| High-fidelity runs avoided (target gate) | 3,543 / 6,200 |
| Estimated saved simulation time (300 s/run assumed) | ~295 h |

The 300 s per high-fidelity run is a configurable assumption, not a measured runtime.

## 6. Negative results

- **Model D** (targeted HS_OC-only fine-tuning): catastrophic forgetting on non-HS_OC
  cases; not deployed.
- **Model E** (continued gentle fine-tuning): worsens HS_OC ETmax/MaxAE; rejected.
- **Checkpoint ensemble (Model A + Model B)**: MAE 0.3464 K, violation 10.74%, worse
  than either member.
- **Inter-model std as risk**: accepted only 0.35% of samples with 29.5% accepted
  violation; mean TTA std is used instead.
- **TTA-only gate**: accepted 0.55% of samples with 29.41% accepted violation.

## 7. Figures

`figures/` contains:

- `risk_coverage.png` — risk--coverage curve (Model C seed 0 gate).
- `gate_ablation.png` — gate signal ablation.
- `conformal_coverage.png` — conformal coverage calibration.
- `failure_cases.png` — low-risk high-error and high-risk low-error cases.
- `budget_curve.png` — selective-simulation budget curves.
- `feedback_ablation.png` — feedback operator comparison.
- `cross_level_bias_variance.png` — bias vs. variance on S5 packages.
- `cross_level_correlation_shift.png` — source--target correlation reversal.
- `cross_level_feature_shift.png` — marginal feature shift.
- `cross_level_adaptation_curve.png` — per-case affine calibration curve.
- `cross_level_case_mae.png` — S5 per-package zero-shot error.
- `s1_eval_per_case.png` — S1 per-case error.
- `s1_eval_error_distribution.png` — S1 error distribution.
- `s1_eval_worst_heatmaps.png` — worst-case heatmaps.

## 8. JSON summaries (`json/`)

- `ensemble_summary.json` — Model C x3 accuracy, gate, conformal, per-case gate.
- `gate_ablation.json` — gate signal ablations.
- `conformal.json` — conformal calibration.
- `per_case_gate.json` — per-case gate statistics.
- `risk_coverage.json` — risk--coverage curve.
- `budget_curve.json` — selective-simulation budget curves.
- `feedback_ablation.json` — feedback operator ablations.
- `protocol.json` — evaluation protocol.
- `latency_cost.json` — latency and cost measurements.
- `cross_level_diagnosis.json` — S4->S5 OOD diagnosis.
- `s4s5_comparison.json` — S4/S5 model comparison.
- `s1_model_metrics.json` — Model A/B/C-seed0/C-seed1/C-seed2/E test metrics.
