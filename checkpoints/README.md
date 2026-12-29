# Checkpoints

Model weights are **not committed** to the repository (they are ignored by `.gitignore`).
They are kept locally under this directory and paired with the cards in `../models/`.

Local layout:

```text
checkpoints/
├── README.md
├── model_b.pt            # Model B (warm-start parent)
├── model_c_seed0.pt      # Model C (seed 0), best single model
├── model_c_seed1.pt      # Model C (seed 1), ensemble member
├── model_c_seed2.pt      # Model C (seed 2), ensemble member
└── model_e.pt            # Model E (negative ablation, optional)
```

Notes:

- **Model A** can be trained from scratch with `scripts/train_s1_3dunet.py` (see
  `../docs/REPRODUCTION.md`).
- **Model D** is not retained (negative ablation).
- **Model C x3 ensemble** is formed at inference time by equal-weight averaging of the
  three `model_c_seed*.pt` weights; no separate ensemble weight file is needed.
- Each weight uses the `s1-3d-v1` schema and must be used with ThermalGate gating / OOD
  checks before reducing high-fidelity simulation.
- Keep the training data version, schema version, random seed, and metrics JSON together
  with the weight when redistributing it.
