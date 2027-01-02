# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.1.0] - 2027-01-02

### Added

- Static PyTorch and NumPy shaped tensor annotations checked by `pyrefly`
  (`pyrefly-torch-stubs` and `pyrefly-numpy-stubs`) across assignment solvers,
  cost functions, Kalman states, data records, lifecycle transitions,
  and the HOTA benchmark harness,
  along with static and runtime shape verification tests.

### Changed

- Widened the supported Python version bound from `>=3.13, <3.14` to `>=3.12`
  and added Python 3.12 to the QA test matrix.
- Switched the static type checker from `pyright` to `pyrefly`.

## [2.0.2] - 2026-12-13

### Added

- `StaticTracker` and `StaticStage`: a tracker step over fixed-capacity tensors
  for a cascade of gated, cost-limited association stages
  with hard-replaced fields, an optional box Kalman state,
  and the standard lifecycle.
  It returns the identifiers of the equivalent `Tracker` pipeline
  and exports with `torch.export.export` as a single graph.
- `CostLimited` and `cost_limited_matching`: assignment with a cost limit
  on the cost-limited objective, which leaves rows and columns without
  allowed pairs out of the solve and traces with `torch.export.export`.
- Tensor-level functions behind existing classes:
  `cosine_distance`, `box_iou_distance`, `kalman_predict`, `kalman_update`,
  and `standard_transitions`.

### Changed

- Require `torchmatch` 2.0.0 or later.
- `lap.Backend.HYBRID` runs the hybrid Hungarian solver of `torchmatch`
  instead of falling back to Munkres with a deprecation warning.

## [2.0.1] - 2026-07-27

### Added

- Tutorial and embedding-filter notebooks now render as native documentation
  pages under `docs/5.notebooks/`, instead of living outside the docs site.
- `[project.urls]` metadata (Repository, Documentation, Issues, Changelog)
  for the PyPI project page.
- A QA workflow that runs lint, type-checking, formatting, and the test
  suite on every push and pull request, rather than only at release time.

### Changed

- Re-locked dependencies, resolving all open Dependabot alerts (jupyter-server,
  jupyterlab, pillow, mistune, tornado, urllib3, setuptools, soupsieve, bleach,
  torch, and other transitive dev/notebook dependencies).
- Switched the static type checker from `ty` to `pyright`.
- Notebook files are now excluded from ruff's lint and format checks; their
  compact, pedagogical style is intentional rather than a rule violation.
