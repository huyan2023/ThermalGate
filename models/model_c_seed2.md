# Model C (seed 2) — gentle HS_OC replay fine-tuned 3D U-Net

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`, `4 x 64 x 64`
- Output: normalized 3D temperature-rise field

## Training method

- Warm start from **Model B**.
- Same gentle HS_OC replay recipe as Model C (seed 0):
  5 epochs, effective stage LR 8e-6, HS_OC replay 2x, hotspot 1.0, top-k 0.5%,
  gradient 0.05, HS_OC top-layer weight 1.5, no hard mining.
- Random seed 2.

## Test results (S1 fixed test set, 6,200 samples)

| Metric | Value |
|---|---:|---:|
| MAE | 0.2673 K |
| RMSE | 0.4112 K |
| MaxAE | 17.2866 K |
| P95 MAE | 0.4740 K |
| ETmax | 0.3145 K |
| Top50 | 0.2680 K |

## Role

- Member of **Model C x3 ensemble** (final primary model).

## Limitations

- HS_OC top-layer hotspots remain the dominant failure mode.
- Shares Model B initialization with the other two ensemble members.
