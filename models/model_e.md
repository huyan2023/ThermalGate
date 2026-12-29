# Model E — continued gentle fine-tuned 3D U-Net (negative ablation)

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`, `4 x 64 x 64`
- Output: normalized 3D temperature-rise field

## Training method

- Warm start from **Model C (seed 0)**.
- 3 epochs of continued gentle replay with HS_OC replay 3x (LR 8e-6, same loss
  weights as Model C).

## Test results (S1 fixed test set, 6,200 samples)

| Metric | Value |
|---|---:|---:|
| MAE | 0.2680 K |
| RMSE | 0.4120 K |
| MaxAE | 17.0940 K |
| P95 MAE | 0.4728 K |
| ETmax | 0.3167 K |
| Top50 | 0.2669 K |

## Result

- Global ETmax / Top50 improve slightly, but **HS_OC ETmax** worsens
  (0.6862/0.6710 K -> 0.6910/0.6821 K) and **MaxAE** worsens
  (16.7812 K -> 17.0940 K); MAE does not improve.
- Rejected; kept as a negative ablation.

## Limitations

- Not recommended for deployment.
