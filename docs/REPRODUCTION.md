# Reproduction Guide

This document describes how to reproduce the S1 3D model training, the ThermalGate
evaluation, and the Model C x3 ensemble. Commands assume the repository root and a
prepared OpenTherm S1 dataset (`data/S1/s1_unified`, see `data/README.md`).

## Environment

```text
Python            3.9+
PyTorch           2.0+  (CUDA 11.8 recommended)
numpy             >=1.23
matplotlib        >=3.6
h5py              >=3.8
scipy             >=1.10
scikit-learn      >=1.2
huggingface_hub   >=0.20
```

Verified environment: Windows 11, Python 3.9.13, PyTorch 2.3.0+cpu for local CPU
evaluation; ModelScope GPU instance for training and ensemble evaluation.

## 1. Install

```bash
git clone https://github.com/huyan2023/ThermalGate.git
cd ThermalGate
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                           # expect 21 passed
```

## 2. Prepare data

```bash
python scripts/prepare_s1_dataset.py \
  --source data/S1/thermal_steady \
  --output data/S1/s1_unified \
  --size 64 --depth 4
```

This writes `data/S1/s1_unified/dataset_meta.json` and per-case
`power.npy`, `temperature.npy`, `layer_mask.npy`, `z.npy`, `split.npy`, `meta.json`.

## 3. Train Model A (3D residual U-Net baseline)

```bash
python scripts/train_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --output checkpoints/model_a \
  --device cuda --batch-size 32 --epochs 100 --seed 0
```

## 4. Fine-tune Model B (combined masked fine-tuning)

```bash
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_a/best_model.pt \
  --output checkpoints/model_b \
  --device cuda --epochs 35 --lr 3e-4
```

## 5. Fine-tune Model C (seeds 0, 1, 2; gentle HS_OC replay)

```bash
# Model C (seed 0): gentle HS_OC replay
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_b/best_model.pt \
  --output checkpoints/model_c_seed0 \
  --device cuda --epochs 5 --lr 8e-6 --hs-oc-replay 2 --seed 0

# Seeds 1 and 2 (same recipe, different seed)
for s in 1 2; do
  python scripts/finetune_s1_3dunet.py \
    --data-root data/S1/s1_unified \
    --init checkpoints/model_b/best_model.pt \
    --output checkpoints/model_c_seed$s \
    --device cuda --epochs 5 --lr 8e-6 --hs-oc-replay 2 --seed $s
done
```

## 6. Evaluate a single model (Model C seed 0)

```bash
python scripts/evaluate_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/model_c_metrics.json \
  --device cuda --batch-size 32
```

Expected test metrics (Model C seed 0):

```text
MAE 0.2675 K | RMSE 0.4124 K | MaxAE 16.7812 K | P95 0.4712 K
ETmax 0.3217 K | Top50 0.2719 K | violation 6.95%
```

## 7. Gate, conformal, risk--coverage, per-case, latency

```bash
python scripts/day1_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c \
  --device cuda
```

The output folder contains the evaluation protocol, per-sample results, risk--coverage
curve, gate ablation, per-case gate statistics, conformal calibration, latency/cost, and
the corresponding figures.

## 8. Budget curves and feedback ablation

```bash
python scripts/day2_best_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_phase2 \
  --device cuda
```

## 9. Model C x3 ensemble (final primary model)

```bash
python scripts/evaluate_three_seed.py \
  --data-root data/S1/s1_unified \
  --checkpoints checkpoints/model_c_seed0/best_model.pt \
                 checkpoints/model_c_seed1/best_model.pt \
                 checkpoints/model_c_seed2/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_ensemble \
  --device cuda --batch-size 8
```

Expected ensemble metrics:

```text
MAE 0.2664 K | RMSE 0.3847 K | MaxAE 17.1100 K | P95 0.4702 K
ETmax 0.3109 K | Top50 0.2648 K | violation 7.10% | AUROC 0.6461
Gate: accept 41.65%, saving 58.35%, accepted MAE 0.1648 K,
      accepted violation 3.49% (random matched 7.16%)
Conformal: 90.19% / 95.04% voxel coverage
```

## 10. 2.5D S4/S5 comparison

```bash
# RFF ensemble baseline
python scripts/benchmark_opentherm_gpu.py --data-level s4 --model rff

# U-Net x3 and U-FNO follow the OpenTherm model interface
# See results/README.md for the summarized comparison and OOD diagnosis
```

## 11. Outputs

| Output | Produced by |
|---|---|
| `out/s1_eval/model_c_metrics.json` | `scripts/evaluate_s1_3dunet.py` |
| `out/s1_eval/thermalgate/model_c/` | `scripts/day1_s1_thermalgate.py` |
| `out/s1_eval/thermalgate/model_c_phase2/` | `scripts/day2_best_s1_thermalgate.py` |
| `out/s1_eval/thermalgate/model_c_ensemble/` | `scripts/evaluate_three_seed.py` |

Pre-computed summaries of these outputs are in `results/json/` and `results/figures/`.

## 12. Troubleshooting

- **OOM during feature extraction**: the OOD component samples 2,000 training inputs and
  preallocates float32 arrays; reduce the sample count if memory is tight.
- **Wrong `case_onehot` shape**: the case vector is read from `x[5:, 0, 0, 0]`; ensure
  the input has 5 base channels plus 8 case channels.
- **Gate accepts ~0.5%**: check that the risk definition uses mean TTA std across
  ensemble members, not inter-model std.
- **Reproducible random query policies**: the random strategy uses a fixed seed (19) and
  5 repeats; the mixed strategy uses a fixed seed per budget.
