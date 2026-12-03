# `hyperdem`

[![CI](https://github.com/prathameshkadam130404/hyperdem/actions/workflows/ci.yml/badge.svg)](https://github.com/prathameshkadam130404/hyperdem/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12–3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](pyproject.toml)

**Pure-PyTorch, Windows-and-Linux native, DEM-native Two-Stream Bidirectional Tripartite GNN `sinter.Decoder` & `sinter.Sampler` for circuit-level qLDPC and hyperedge Quantum Error Correction.**

> **Current Release (`v0.1.0`)**: Foundation milestone — canonical DEM compiler, dual SHA-256 DEM provenance, pickle-free `safetensors` artifacts, native `sinter.Decoder` & `sinter.SoftSampler` contracts, CI/CD, and governance. Full Two-Stream GNN kernels and Day-1 RTX 4050 Go/No-Go benchmarks are scheduled in Phase 2 (`v0.2.0`).

---

## Why `hyperdem`?

- **Code-Agnostic Circuit-Level DEMs**: Parses any intact correlated `stim.DetectorErrorModel` directly into a tripartite `(Detectors <-> Faults <-> Observables)` representation—no CSS splitting, no hardcoded 2D surface-code grids.
- **Zero-Extension Pure-PyTorch Portability**: Runs natively on Windows + Python 3.13 + CUDA (`cu128`) or CPU without `torch-scatter`, `pyg-lib`, `triton`, or Rust build failures.
- **First-Class `sinter` Integration**: Exposes both `HyperDemDecoder(sinter.Decoder)` (with CPU zero-syndrome short-circuit and `decode_via_files`) and `HyperDemSoftSampler(sinter.Sampler)` (for confidence-based post-selection Pareto sweeps).
- **Pickle-Free & Provenance-Verified**: Uses `safetensors` + Pydantic manifests with zero-copy header verification of canonical `dem_topology_sha256` and `dem_exact_sha256` digests before allocating GPU memory.

---

## Quickstart (3-Line `sinter` Integration)

```python
import sinter
from hyperdem import HyperDemDecoder

decoder = HyperDemDecoder(artifact_dir="artifacts/my_model", device="cpu")
stats = sinter.collect(
    num_workers=2,
    tasks=[...],
    decoders=["pymatching", "hyperdem"],
    custom_decoders={"hyperdem": decoder},
)
```

---

## Installation & D-Drive-Only Workspace Setup

On Windows machines with limited `C:` space, keep all caches, virtual environments, and temp files strictly on `D:`:

```powershell
# Dot-source D-drive cache/TEMP isolation first
. .\scripts\env.ps1

# Install with CUDA 12.8 PyTorch + QEC baselines + dev tools
uv sync --locked --extra cu128 --extra baselines --group dev

# Or CPU-only
uv sync --locked --extra cpu --extra baselines --group dev
```

Verify installation:

```powershell
. .\scripts\env.ps1
uv run hyperdem version
uv run pytest
```

---

## Documentation & Governance

- [Master Plan](docs/PLAN.md)
- [Architecture Overview](docs/architecture/system-overview.md)
- [Architecture Decision Records (ADRs)](docs/adr/INDEX.md)
- [Technical Specifications](docs/specs/model-spec.md)
- [Live State Tracker](docs/STATE.md)

## Citation

See [CITATION.cff](CITATION.cff).
