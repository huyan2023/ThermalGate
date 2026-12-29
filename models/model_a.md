# Model A — 3D residual U-Net basline

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`, `4 x 64 x 64`
- Output: normalized 3D temperature-rise field
- Masking: only valid layers (`layer_mask > 0`) contribute to loss and evaluation

## Training method

- Trained from scratch for 100 epochs.
- Optimizer: AdamW + cosine annealing, LR 3e-4, weight decay 1e-4, batch size 32,
  mixed precision.
- Loss: masked MSE + 0.2 * L1 + 0.5 * hotspot (top 1% hottest valid voxels).
- Data: unified S1 training splet (23,200 samples, all cases); random seed 0.

## Test results (S1 fixed test set, 6,200 samples)

| Metric | Value |
|---|---:|---:|
| MAE | 0.4434 K |
| RMSE | 0.6316 K |
| MaxAE | 19.6931 K |
| P95 MAE | 0.7662 K |
| ETmax | 0.5911 K |
| Top50 | 0.4632 K |
| Violation rate | 23.94% |

## Role

- Baseline for the S1 3D study.
- Initialization for Model B.

## Limitations

- Large hotspot error and high violation rate.
- Requires further fine-tuning before use.
