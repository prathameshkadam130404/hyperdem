---
status: accepted
date: 2026-12-03
decision-makers:
  - Prathamesh Kadam
---

# ADR-0003: Pickle-Free `safetensors` Artifacts & Strict D-Drive `uv` / Windows Py3.13 Stack

## Context and Problem Statement

PyTorch 2.6+ defaults `torch.load` to `weights_only=True`, breaking legacy pickled checkpoints containing NumPy RNG tuples. Locally, `C:` has only `12.05 GB` free while `D:` has `94.71 GB` free, and several QEC/GPU packages (`stim<1.16`, `stimbposd<0.2`, `tesseract-decoder`, `relay-bp`) have `cp313-win_amd64` wheel traps.

## Decision Drivers

- Zero `weights_only=False` or arbitrary pickle execution in artifacts and checkpoints.
- Zero `C:` disk spillover during `uv sync --extra cu128`, Hugging Face downloads, or training.
- Zero-build `cp313-win_amd64` installation on Windows and Linux.

## Considered Options

- Standard `torch.save` `.pt` bundles + default `C:` caches.
- **`safetensors` + Pydantic `manifest.json` + JSON Python/NumPy RNG + `D:\QMLA\.cache\` 3-layer isolation + pinned `cp313-win_amd64` wheels**.

## Decision Outcome

Chosen option: **`safetensors` + Pydantic manifest + zero-copy header provenance + 3-layer D-drive isolation (`uv.toml`, `scripts/env.ps1`, `.agents/hooks/guard_engineering.py`)**.

### Consequences

- Inference artifacts inspect DEM hashes zero-copy before GPU allocation and resist tampering via SHA-256 verification.
- Cross-platform `uv.lock` resolves cleanly with mutually exclusive `cpu` / `cu128` extras.

## Confirmation

Verified by `tests/unit/test_artifacts.py` and `tests/unit/test_governance_hooks.py`.
