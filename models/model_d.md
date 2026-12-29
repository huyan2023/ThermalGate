# Model D — targeted HS_OC fine-tuned 3D U-Net (negative ablation)

## Model

- Architecture: 3D residual U-Net
- Parameters: 5,739,553
- Input schema: `s1-3d-v1`, `[power, x, y, z, layer_mask, case_onehot(8)]`
- Output: normalized 3D temperature-rise field

## Training method

- Warm start from **Model B**.
- Target-oriented HS_OC-only fine-tuning, configured by `configs/s1_hsoc_targeted.yaml`:
  - HS_OC cases only;
  - 128 grid, depth 4, batch size 16;
  - 20 epochs, LR 3e-5;
  - hotspot weight 2.0, top-k 0.1%, gradient weight 0.2,
    HS_OC top-layer weight 3.0, hard-sample ratio 0.3.

## Result

- Improves HS_OC slightly, but causes **catastrophic forgetting** on non-HS_OC cases.
- Full deployment metrics are not retained; kept as a negative ablation showing that
  aggressive package-only fine-tuning is not safe.

## Why it is kept

- Demonstrates that package-targeted over-training hurts overall reliability.
- Motivates the gentle replay strategy of Model C (small LR, 5 epochs, no hard mining).

## Limitations

- Not recommended for deployment.
