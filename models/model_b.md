# Model B — combined masked fine-tuned 3D U-Net

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`, `4 x 64 x 64`
- Output: normalized 3D temperature-rise field

## Training method

- Warm start from **Model A**.
- 35 epochs of combined masked fine-tuning, with a four-stage curriculum from
  `configs/s1_3dunet_finetune.yaml`:
  - stabilize: 5 epochs, LR 1e-4, hotspot weight 1.0, top-k 0.5%, gradient 0.05,
    HS_OC top-layer weight 1.0, hard-sample ratio 0.0;
  - hotspot: 15 epochs, LR 7e-5, hotspot 2.0, top-k 0.2%, gradient 0.1,
    HS_OC top-layer 2.0, hard-sample ratio 0.1;
  - hard mining: 15 epochs, LR 3e-5, hotspot 2.0, top-k 0.2%, gradient 0.1,
    HS_OC top-layer 2.0, hard-sample ratio 0.2;
  - cooldown: 5 epochs, LR 1e-5, hotspot 1.5, top-k 0.3%, gradient 0.1,
    HS_OC top-layer 1.5, hard-sample ratio 0.1.
- Loss: masked MSE + 0.2 * L1 + hotspot + gradient, valid-layer mask enforced.
- Random seed 0 (for the warm-start used by Model C).

## Test results (S1 fixed test set, 6,200 samples)

| Metric | Value |
|---|---:|---:|
| MAE | 0.2686 K |
| RMSE | 0.4127 K |
| MaxAE | 17.4550 K |
| P95 MAE | 0.4747 K |
| ETmax | 0.3274 K |
| Top50 | 0.2780 K |
| Violation rate | 7.55% |

## Role

- Warm-start parent for Model C (seeds 0/1/2) and Model D.
- Comparison model showing the gain of combined masked fine-tuning over Model A.

## Limitations

- HS_OC top-layer hotspots remain the main weakness.
- Used as an intermediate model; Model C improves over it.
