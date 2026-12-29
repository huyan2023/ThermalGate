# Models

## Architecture

All S1 3D models share the same compact **3D residual U-Net**:

- Parameters: **5,739,553**
- Input schema: `s1-3d-v1`, 13 channels:
  `[power, x, y, z, layer_mask, case_onehot(8)]`, shape `4 x 64 x 64`
- Output: normalized 3D temperature-rise field
- Masking: only valid layers (`layer_mask > 0`) contribute to loss and metrics
- Backbone: four encoder/decoder levels, base width 16 (channels 16/32/64/128,
  bottleneck 256), residual 3D convolution blocks, GroupNorm, transposed-conv
  decoder, 1 x 1 head.

## Model names and training methods

The model names in this repository are descriptive symbols; internal experiment
codenames are not used.

| Name | Training method | Role |
|---|---|---|
| **Model A** | 3D residual U-Net trained from scratch: 100 epochs, AdamW + cosine, LR 3e-4, masked MSE + 0.2 L1 + 0.5 hotspot (top 1%). | Baseline |
| **Model B** | Model A warm start; 35 epochs combined masked fine-tuning (masked MSE/L1, hotspot 0.5 -> 1.0, top-k 0.5%, gradient 0.02 -> 0.05, HS_OC top-layer weight 1.0 -> 1.5, curriculum from `configs/s1_3dunet_finetune.yaml`). | Warm-start parent |
| **Model C (seed 0/1/2)** | Model B warm start; 5 epochs gentle HS_OC replay fine-tuning: LR 8e-6, HS_OC replay 2x, hotspot 1.0, top-k 0.5%, gradient 0.05, HS_OC top-layer weight 1.5, no hard mining. Seeds 0, 1, 2 use the same recipe. | Model C (seed 0) is the best single model |
| **Model C x3 ensemble** | Equal-weight average of the three Model C members (seeds 0/1/2). Risk uses the mean TTA standard deviation across members. | **Final primary model** |
| **Model D** | Model B warm start; targeted HS_OC-only fine-tuning (HS_OC cases only, 128 grid, 20 epochs, stronger hotspot / HS_OC top-layer / hard-sample weights per `configs/s1_hsoc_targeted.yaml`). | Negative ablation (catastrophic forgetting on non-HS_OC cases) |
| **Model E** | Model C (seed 0) warm start; 3 epochs continued gentle replay with HS_OC replay 3x. | Negative ablation (HS_OC ETmax/MaxAE worsen) |

## S1 test results

Fixed test set: 6,200 samples; only valid layers are evaluated.

| Model | MAE (K) | RMSE (K) | MaxAE (K) | P95 (K) | ETmax (K) | Top50 (K) | Violation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A | 0.4434 | 0.6316 | 19.6931 | 0.7662 | 0.5911 | 0.4632 | 23.94% |
| Model B | 0.2686 | 0.4127 | 17.4550 | 0.4747 | 0.3274 | 0.2780 | 7.55% |
| Model C (seed 0) | 0.2675 | 0.4124 | **16.7812** | 0.4712 | 0.3217 | 0.2719 | **6.95%** |
| Model C (seed 1) | 0.2678 | 0.4114 | 17.2625 | 0.4737 | 0.3163 | 0.2716 | --- |
| Model C (seed 2) | 0.2673 | 0.4112 | 17.2866 | 0.4740 | 0.3145 | 0.2680 | --- |
| **Model C x3 ensemble** | **0.2664** | **0.3847** | 17.1100 | **0.4702** | **0.3109** | **0.2648** | 7.10% |
| Model E | 0.2680 | 0.4120 | 17.0940 | 0.4728 | 0.3167 | 0.2669 | --- |

## Weights and model cards

Model weights are **not committed** to this repository. They are hosted on
Hugging Face / ModelScope together with the cards in this directory:

| Model | Weight file | Card |
|---|---|---|
| Model A | train from scratch (`model_a.pt` if saved) | [model_a.md](model_a.md) |
| Model B | `model_b.pt` | [model_b.md](model_b.md) |
| Model C (seed 0) | `model_c_seed0.pt` | [model_c_seed0.md](model_c_seed0.md) |
| Model C (seed 1) | `model_c_seed1.pt` | [model_c_seed1.md](model_c_seed1.md) |
| Model C (seed 2) | `model_c_seed2.pt` | [model_c_seed2.md](model_c_seed2.md) |
| Model D | not retained (negative ablation) | [model_d.md](model_d.md) |
| Model E | `model_e.pt` (negative ablation, optional) | [model_e.md](model_e.md) |

Place downloaded weights under `checkpoints/` with the names above (see
`checkpoints/README.md`).

## Intended use and scope

- **Intended:** fast 3D thermal prediction on S1-like structures, candidate ranking
  during early design exploration, and front-end surrogate for ThermalGate
  confidence gating and selective simulation.
- **Out of scope:** signoff-grade thermal analysis, measured silicon temperature
  prediction without calibration, unseen package topologies or new materials without
  OOD checking, and structures outside the validated `s1-3d-v1` schema.

## Known limitations

- HS_OC top-layer hotspots remain the dominant failure mode.
- The 64 x 64 resampling of the original 151 x 151 grid loses part of the hotspot peak.
- Model C x3 members share the same Model B initialization and differ only by random
  seed; this is a fine-tuning ensemble, not three independent trainings.
- Model weights must be used with the ThermalGate gate / OOD checks before reducing
  high-fidelity simulation.
