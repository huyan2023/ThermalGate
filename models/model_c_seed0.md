# Model C (seed 0) — gentle HS_OC replay fine-tuned 3D U-Net

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`, `4 x 64 x 64`
- Output: normalized 3D temperature-rise field

## Training method

- Warm start from **Model B**.
- 5 epochs of gentle HS_OC replay fine-tuning:
  - effective stage LR 8e-6;
  - HS_OC replay 2x (HS_OC oversampled);
  - hotspot weight 1.0; top-k 0.5%; gradient weight 0.05;
  - HS_OC top-layer weight 1.5; hard mining 0.
- Random seed 0.
- Same recipe is used for seeds 1 and 2 (Model C seed 1 / seed 2).

## Test results (S1 fixed test set, 6,200 samples)

| Metric | Value |
|---|---:|---:|
| MAE | 0.2675 K |
| RMSE | 0.4124 K |
| MaxAE | 16.7812 K |
| P95 MAE | 0.4712 K |
| ETmax | 0.3217 K |
| Top50 | 0.2719 K |
| Violation rate | 6.95% |

## Role

- **Best single model** for S1 3D.
- Member of **Model C x3 ensemble** (final primary model).
- Init for Model E (negative ablation).

## Intended use and limitations

- Intended: S1-like 3D thermal prediction and ThermalGate front-end.
- Limits: HS_OC top-layer hotspots; 64 x 64 resampling loses part of the original
  hotspot peak; does not replace signoff-grade thermal analysis.
