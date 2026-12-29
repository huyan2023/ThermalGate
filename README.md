# ThermalGate

**Confidence-gated selective simulation for cross-package 2.5D/3D-IC thermal prediction.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-available-brightgreen)](docs/README.md)

ThermalGate treats AI thermal prediction as a **trust–verify–feedback** system rather than
an unconditional replacement for high-fidelity simulation. It combines fast thermal
surrogates, out-of-distribution (OOD) aware risk scoring, confidence gating, selective
simulation, and residual feedback to reduce expensive solver calls while controlling
hotspot and worst-case errors.

## Overview

AI thermal models can be accurate on known package families but fail silently on unseen
packages. Average temperature error is not enough: engineering decisions depend on peak
temperature, hotspot location, tail error, and whether the model knows when it is wrong.

ThermalGate answers four questions:

1. How fast can the temperature field be predicted?
2. When should the prediction be trusted?
3. Which candidates deserve high-fidelity simulation?
4. How can selected simulation labels improve later predictions?

The loop is: **predict** a temperature field -> estimate a **risk** score ->
**gate** accept/reject -> allocate a **selective simulation** budget ->
feed residuals back and **calibrate**. The same framework is used for 2.5D method
development (OpenTherm S4/S5) and 3D deployment validation (OpenTherm S1); the two
regimes share metrics and protocol but never share data.

![ThermalGate framework](assets/framework_thermalgate.png)

## Key results

### OpenTherm S4/S5 (2.5D cross-package)

| Model | S4 MAE (K) | S4 ETmax (K) | S5 zero-shot MAE (K) | S5 ETmax (K) | S5 Top50 (K) | Failure AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFF ensemble | 3.9324 | 4.5839 | 24.0634 | 32.4558 | 25.2877 | 0.6880 |
| U-Net x3 | 0.8296 | 0.6335 | **18.4440** | **25.6286** | **19.4241** | **0.9035** |
| U-FNO | **0.7213** | **0.5351** | 27.5360 | 34.4328 | 29.0797 | 0.8547 |

- U-FNO is best within the source distribution (S4) but its S5 error is dominated by
  systematic package-level bias (91.2% of the MSE in Case 11).
- Source/target feature correlations reverse from S4 to S5 (log total power vs. height:
  +0.630 -> -0.902), explaining shortcut learning and OOD failure.
- U-FNO's TTA standard deviation is nearly uninformative on S5 (Spearman ~0.048).
- Per-case affine calibration with only 10 labels reduces U-FNO holdout MAE from
  27.605 K to 5.321 K.

### OpenTherm S1 3D models

Model naming and training methods are defined in [`models/README.md`](models/README.md).

| Model | MAE (K) | RMSE (K) | MaxAE (K) | P95 (K) | ETmax (K) | Top50 (K) | Violation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A | 0.4434 | 0.6316 | 19.6931 | 0.7662 | 0.5911 | 0.4632 | 23.94% |
| Model B | 0.2686 | 0.4127 | 17.4550 | 0.4747 | 0.3274 | 0.2780 | 7.55% |
| Model C (seed 0) | 0.2675 | 0.4124 | **16.7812** | 0.4712 | 0.3217 | 0.2719 | **6.95%** |
| **Model C x3 ensemble** | **0.2664** | **0.3847** | 17.1100 | **0.4702** | **0.3109** | **0.2648** | 7.10% |

The final primary model is the **Model C x3 ensemble**: the equal-weight average of three
Model C members (seeds 0, 1, 2). Model C (seed 0) is the best single model.
Model D and Model E are negative ablations (see `models/` and `results/README.md`).

### S1 ThermalGate

| Gate | Accept | Saving | Accepted MAE | Accepted violation | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Model B combined | 42.24% | 57.76% | 0.1680 K | 3.82% | 0.6405 |
| Model C (seed 0) combined | 42.85% | 57.15% | 0.1708 K | 3.54% | 0.6439 |
| **Model C x3 combined** | **41.65%** | **58.35%** | **0.1648 K** | **3.49%** | **0.6461** |
| Random matched | 41.65% | 58.35% | --- | 7.16% +- 0.40% | --- |

Conformal 90%/95% voxel coverage: **90.19% / 95.04%**.
Failure AUROC 95% CI: **[0.6218, 0.6738]**.

## Project structure

```text
.
├── thermal_gate/          # Core package: models, gate, selective simulation, demo
├── scripts/               # Training, evaluation, gating, analysis entry points
├── configs/               # Reproducible experiment configurations
├── models/                # Model overview, training methods, and model cards
├── data/                  # Data contents, sources, and usage (no data files)
├── results/               # Result summary, result figures, JSON summaries
│   ├── README.md
│   ├── figures/           # Result charts
│   └── json/              # Machine-readable result summaries
├── assets/                # Project framework figures
├── docs/                  # Documentation: schema, reproduction guide
├── tests/                 # Unit and integration tests
├── checkpoints/           # Local model weights (ignored by git) + README
├── .github/               # CI workflow and issue / PR templates
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── LICENCE
├── NOTICE.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
├── CITATION.cff
├── README.md
└── README.zh-CN.md
```

### Directory and file roles

| Path | Role |
|---|---|
| `README.md` / `README.zh-CN.md` | Project overview, structure, results, usage (English / Chinese). |
| `LICENSE` | MIT license. |
| `NOTICE.md` | Third-party licenses and provenance. |
| `CONTRIBUTING.md` | Contribution guide. |
| `CODE_OF_CONDUCT.md` | Code of conduct. |
| `SECURITY.md` | Security / vulnerability reporting policy. |
| `CHANGELOG.md` | Version history. |
| `CITATION.cff` | Software citation metadata. |
| `pyproject.toml` | Package / build metadata, dependencies, lint config. |
| `requirements.txt` / `requirements-dev.txt` | Runtime / development dependency lists. |
| `.gitignore` | Files and directories excluded from version control. |
| `.github/workflows/ci.yml` | CI: tests, lint, package build. |
| `.github/PULL_REQUEST_TEMPLATE.md` | Pull-request template. |
| `.github/ISSUE_TEMPLATE/bug_report.md` | Bug-report template. |
| `.github/ISSUE_TEMPLATE/feature_request.md` | Feature-request template. |
| `thermal_gate/` | Core Python package (see below). |
| `scripts/` | Command-line entry points (see below). |
| `configs/` | `s1_3dunet_finetune.yaml` (curriculum for Model B), `s1_hsoc_targeted.yaml` (Model D), `s1_eval.yaml` (single-model evaluation), `s4_ufno.yaml` / `s4_unet.yaml` (2.5D source training). |
| `models/` | `README.md` + cards `model_a.md`, `model_b.md`, `model_c_seed0/1/2.md`, `model_d.md`, `model_e.md`. |
| `data/` | `README.md` only: data contents, provenance, licenses, splits, usage. |
| `results/` | `README.md` (result tables), `figures/` (14 charts), `json/` (12 summaries). |
| `assets/` | `framework_thermalgate.png` (framework overview), `thermal_gate_framework.png` (research loop). |
| `docs/` | `README.md` (doc index), `REPRODUCTION.md` (reproduction commands), `s1_schema.md` (`s1-3d-v1` schema). |
| `tests/` | `test_core.py`, `test_advanced_experiments.py`, `test_chiptherm_pipeline.py`, `__init__.py` (21 tests). |
| `checkpoints/` | `README.md` + local model weights (ignored by git): `model_b.pt`, `model_c_seed0.pt`, `model_c_seed1.pt`, `model_c_seed2.pt`, `model_e.pt`. |

#### `thermal_gate/` package

| File | Role |
|---|---|
| `core.py` | Core selective-simulation loop: samples, prediction, risk scores, gate calibration, query selection, metrics. |
| `app.py` | Dependency-free web UI / API for the synthetic ThermalGate demo. |
| `index.html` | Demo front-end. |
| `chiptherm_model.py` | ThermalU-Net architecture for the ChipTherm reference model. |
| `chiptherm_pipeline.py` | ChipTherm pretraining and trust-gated pipeline. |
| `advanced_experiments.py` | Advanced gating / selective-simulation / feedback experiments. |
| `real_pipeline.py` | Lightweight OpenTherm S4/S5 surrogate and selective-simulation pipeline. |
| `week2_diagnosis.py` | Cross-package error diagnosis on cached S5 predictions. |
| `__init__.py` | Package init. |

#### `scripts/` entry points

| File | Role |
|---|---|
| `prepare_s1_dataset.py` | Unify OpenTherm S1 into the `s1-3d-v1` schema. |
| `train_s1_3dunet.py` | Train Model A (3D residual U-Net) from scratch. |
| `finetune_s1_3dunet.py` | Fine-tune Model B / Model C / negative abations. |
| `evaluate_s1_3dunet.py` | Evaluate a single model checkpoint on S1. |
| `analyze_s1_eval.py` | Per-sample / per-case error analysis and worst-case heatmaps. |
| `build_s1_thermalgate.py` | Build a label-free ThermalGate from the S1 model. |
| `day1_s1_thermalgate.py` | Protocol, calibration, risk--coverage, gate ablation, per-case, conformal, latency. |
| `day2_best_s1_thermalgate.py` | Phase-2 budget curves and feedback ablation for Model C (seed 0). |
| `day2_s1_thermalgate.py` | Legate baseline + Model B checkpoint-ensemble negative ablation. |
| `evaluate_three_seed.py` | Evaluate the Model C x3 ensemble (gate, conformal, AUROC). |
| `benchmark_opentherm_gpu.py` | Benchmark OpenTherm UNet / UFNO training speed on GPU. |
| `compare_trained_models.py` | Compare RFF, U-Net x3, U-FNO on S4/S5 splits. |
| `export_official_predictions.py` | Export predictions with the official data provider / layout. |
| `export_trained_predictions.py` | Export UNet / UFNO predictions to a unified NPZ cache. |
| `diagnose_cross_level.py` | S4 -> S5 OOD diagnosis and adaptation budgets. |
| `run_demo.py` | Launch the synthetic ThermalGate demo. |
| `run_real_pipeline.py` | Run the OpenTherm real pipeline. |
| `run_chiptherm_pipeline.py` | Run the ChipTherm pipeline. |
| `train_ufno_s1_s2.sh` | Shell launcher for U-FNO / U-Net source training. |
| `README.md` / `__init__.py` | Script index / package init. |

#### Local-only (ignored by `.gitignore`)

- `checkpoints/*.pt` — local model weights (see `checkpoints/README.md`); not push to git.
- `paper/` — local manuscript sources and compiled PDFs; not part of the repository content.

## Data

Datasets are **not committed**. See [`data/README.md`](data/README.md) for the full data
description (contents, source, license, splits, usage).

| Dataset | Samples | Use |
|---|---:|---|---|
| OpenTherm S2–S5 | 50,000 | 2.5D layout / material / cooling / cross-package OOD |
| OpenTherm S1 steady | 32,000 | 3D-IC fixed-design thermal tasks |
| OpenTherm S1 transient | 13,000 | Future transient extension |

Sources:

- https://github.com/Day333/OpenTherm
- https://huggingface.co/datasets/day3/IC-ThermBench-S2-S5
- https://huggingface.co/datasets/day3/thermal-l1-staging

## Models

See [`models/README.md`](models/README.md) and the model cards in [`models/`](models/).
Model weights are not committed; download them from the model host (Hugging Face /
ModelScope) into `checkpoints/` (see `checkpoints/README.md`).

| Name | Training method | Role |
|---|---|---|
| Model A | 3D residual U-Net from scratch: 100 epochs, masked MSE/L1 + hotspot loss. | Baseline |
| Model B | Model A + 35 epochs combined masked fine-tuning (hotspot, gradient, HS_OC top-layer weighting, curriculum). | Warm-start parent |
| Model C (seed 0/1/2) | Model B + 5 epochs gentle HS_OC replay fine-tuning: LR 8e-6, HS_OC replay 2x, no hard mining. | Model C (seed 0): best single model |
| Model C x3 ensemble | Equal-weight average of the three Model C members. | **Final primary model** |
| Model D | Targeted HS_OC-only fine-tuning (negative ablation: catastrofic forgetting). | Negative ablation |
| Model E | Continued gentle fine-tuning from Model C (negative ablation: HS_OC ETmax/MaxAE worsen). | Negative ablation |

## Results and figures

- [`results/README.md`](results/README.md): full result tables and analysis.
- [`results/figures/`](results/figures/): result charts (risk--coverage, gate ablation,
  conformal coverage, failure cases, budget curves, feedback ablation, cross-level OOD
  diagnosis, per-case errors, worst-case heatmaps).
- [`results/json/`](results/json/): machine-readable result summaries.
- [`assets/`](assets/): project framework figures.

## Installation

```bash
git clone https://github.com/huyan2023/ThermalGate.git
cd ThermalGate
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

### Synthetic ThermalGate demo

```bash
thermal-gate-demo --port 8000
```

or:

```bash
python scripts/run_demo.py --port 8000
```

### Run tests

```bash
pytest
```

### Prepare unified S1 data

```bash
python scripts/prepare_s1_dataset.py \
  --source data/S1/thermal_steady \
  --output data/S1/s1_unified \
  --size 64 --depth 4
```

### Train Model A (baseline)

```bash
python scripts/train_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --output checkpoints/model_a \
  --device cuda --batch-size 32 --epochs 100
```

### Fine-tune Model B and Model C

```bash
# Model B (combined masked fine-tuning)
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_a/best_model.pt \
  --output checkpoints/model_b \
  --device cuda --epochs 35 --lr 3e-4

# Model C (seed 0; repeat with --seed 1 / --seed 2 for ensemble members)
python scripts/finetune_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --init checkpoints/model_b/best_model.pt \
  --output checkpoints/model_c_seed0 \
  --device cuda --epochs 5 --lr 8e-6 --hs-oc-replay 2 --seed 0
```

### Evaluate a checkpoint

```bash
python scripts/evaluate_s1_3dunet.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/model_c_metrics.json \
  --device cuda --batch-size 32
```

### Gate, conformal, risk--coverage, per-case, latency

```bash
python scripts/day1_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c \
  --device cuda
```

### Budget curves and feedback ablation

```bash
python scripts/day2_best_s1_thermalgate.py \
  --data-root data/S1/s1_unified \
  --checkpoint checkpoints/model_c_seed0/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_phase2 \
  --device cuda
```

### Evaluate the Model C x3 ensemble (final primary model)

```bash
python scripts/evaluate_three_seed.py \
  --data-root data/S1/s1_unified \
  --checkpoints checkpoints/model_c_seed0/best_model.pt \
                 checkpoints/model_c_seed1/best_model.pt \
                 checkpoints/model_c_seed2/best_model.pt \
  --output out/s1_eval/thermalgate/model_c_ensemble \
  --device cuda --batch-size 8
```

See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the full reproduction guide and
[`configs/`](configs/) for experiment configurations.

## Training strategy

The S1 model progression is:

1. **Model A** — 3D residual U-Net trained from scratch (100 epochs).
2. **Model B** — combined masked fine-tuning (35 epochs): mask loss + hotspot +
   gradient + HS_OC top-layer weighting + curriculum.
3. **Model C** — gentle HS_OC replay fine-tuning (5 epochs, LR 8e-6, HS_OC replay 2x,
   no hard mining); seeds 0/1/2; equal-weight average gives Model C x3 ensemble.
4. **Negative ablations** — Model D (HS_OC-only aggressive fine-tuning; catastrofic
   forgetting) and Model E (continued training; HS_OC ETmax/MaxAE worsen).

Configuration templates are in [`configs/`](configs/).

## Lessons learned

1. **Fix the schema before scaling training.** Different grids, layer counts, units, and
   axis orders can dominate model error.
2. **Use valid-layer masks.** Padding layers must not contribute to training loss or
   evaluation metrics.
3. **Separate average error from hotspot error.** Low MAE can coexist with large
   ETmax/Top50 failures.
4. **Do not trust one uncertainty signal.** TTA disagreement may be uncorrelated with OOD
   error; combined risk is required.
5. **Evaluate by package family.** Random sample splits can hide cross-package failure.
6. **Use hard examples carefully.** Dynamic mining improves worst cases but can overfit a
   small subset.
7. **Combine complementary loss terms in one run.** Masked loss, hotspot loss, gradient
   loss, layer weighting, and hard mining address different error sources.
8. **Use targeted fine-tuning carefully.** Gentle replay works; aggressive package-only
   fine-tuning (Model D) causes catastrophic forgetting.
9. **Use ensembles carefully.** Equal-weight ensembles with weak checkpoints hurt; the
   three-seed ensemble of the same good recipe (Model C x3) works.

## Roadmap

- [x] S4/S5 model comparison
- [x] ThermalGate gating and selective simulation
- [x] Cross-level OOD diagnosis
- [x] S1 unified schema and 3D U-Net baseline
- [x] Masked combined fine-tuning (Model B)
- [x] Gentle HS_OC replay fine-tuning (Model C, best single model)
- [x] Three-seed fine-tuning ensemble (Model C x3, final primary model)
- [x] 3D ThermalGate evaluation (TTA + OOD proxy + gating + selective simulation)
- [x] Conformal calibration and failure AUROC
- [ ] Structure-varying 3D dataset with TSV/TIM/micro-bump
- [ ] High-fidelity and measured validation

## License

Code is released under the [MIT License](LICENSE). Third-party code and datasets retain
their original licenses; see [NOTICE.md](NOTICE.md).

## Disclaimer

ThermalGate is a research framework. Simulator labels are not measured silicon
temperatures. The project does not replace signoff-grade thermal analysis, reliability
verification, or experimental validation.
