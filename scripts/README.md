# Scripts

All command-line entry points are centralized here. Install the package first:

```bash
pip install -e .
```

## Data and schema

```bash
python scripts/prepare_s1_dataset.py --help
```

## S1 3D training and evaluation

```bash
python scripts/train_s1_3dunet.py --help
python scripts/evaluate_s1_3dunet.py --help
python scripts/analyze_s1_eval.py --help
python scripts/finetune_s1_3dunet.py --help
```

## ThermalGate gating and selective simulation

```bash
python scripts/build_s1_thermalgate.py --help
python scripts/day1_s1_thermalgate.py --help
python scripts/day2_s1_thermalgate.py --help
python scripts/day2_best_s1_thermalgate.py --help
python scripts/evaluate_three_seed.py --help
```

`day2_s1_thermalgate.py` covers the legate baseline + Model B checkpoint-ensemble
negative ablation; `day2_best_s1_thermalgate.py` is the phase-2 budget / feedback
evaluation for Model C (seed 0).

## S4/S5 comparison

```bash
python scripts/benchmark_opentherm_gpu.py --help
python scripts/export_official_predictions.py --help
python scripts/export_trained_predictions.py --help
python scripts/compare_trained_models.py --help
python scripts/diagnose_cross_level.py --help
```

## Demo and pipelines

```bash
python scripts/run_demo.py
python scripts/run_real_pipeline.py --help
python scripts/run_chiptherm_pipeline.py --help
```

## U-FNO training

```bash
bash scripts/train_ufno_s1_s2.sh
```
