# Contributing

Thanks for your interest in ThermalGate.

## Development setup

```bash
git clone <your-repo-url>
cd project_1_thermal_gate
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Guidelines

- Keep the core package under `thermal_gate/`.
- Put command-line entry points under `scripts/`.
- Add reproducible configurations under `configs/`.
- Add tests for every changed public behavior.
- Do not commit datasets, checkpoints, logs, or generated Office/PDF reports.
- Document data licenses and simulator provenance.
- Report both average and worst-case thermal metrics.

## Pull request checklist

- [ ] Tests pass.
- [ ] New scripts are listed in `scripts/README.md`.
- [ ] Data/config changes are documented.
- [ ] No credentials or private tokens are included.
- [ ] Results can be reproduced from the documented command.
