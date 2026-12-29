# Changelog

All notable changes to ThermalGate are documented here.

The format is based on Keep a Changelog and
this project adheres to Semantic Versioning.

## [0.1.0] - 2026-12-27

### Added
- Confidence-gated selective-simulation framework (ThermalGate) with OOD-aware risk,
  calibrated gate, budgeted selective simulation, and residual feedback.
- 3D residual U-Net surrogate for OpenTherm S1 with masked composite loss and
  gentle HS_OC replay fine-tuning.
- Three-seed fine-tuning ensemble as the final primary model.
- Conformal calibration with 90%/95% voxel-level coverage.
- 2.5D S4/S5 cross-package OOD diagnosis (bias/variance, feature correlation reversal,
  per-case affine calibration).
- Unified `s1-3d-v1` data schema with valid-layer masking and case one-hot encoding.
- Reproducible evaluation scripts and JSON artifacts for all reported numbers.
- Open-source packaging: MIT license, third-party NOTICE, model cards, data card,
  reproduction guide, and CI workflow.

### Changed
- Final S1 primary model updated from Model C (seed 0, single model) to the Model C x3
  ensemble. Model C (seed 0) remains the best single model for MaxAE.
- Gate risk definition standardized to mean TTA std across ensemble members.

### Deprecated
- Model D (HS_OC-only aggressive fine-tuning) and Model E (continued training) are
  retained as negative ablations and are not used for deployment.

### Removed
- No public API removals in v0.1.0.
