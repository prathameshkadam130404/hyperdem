# `hyperdem` Live State Tracker

- **Current Phase**: Phase 1 (`v0.1.0`) Complete — Repository, D-Drive Isolation, DEM Compiler, `sinter` Contract & CI Foundation
- **Active Milestone**: `M1 / v0.1.0` (awaiting spec lock to start `M2 / v0.2.0`)
- **Last Updated**: `2026-12-03`
- **Active Branch / Commit**: `main` @ `0e0d0ee` (`https://github.com/prathameshkadam130404/hyperdem`)
- **Hardware & Storage**: RTX 4050 Laptop (6 GB VRAM), i7 CPU, 16 GB RAM, Win64 Python `3.13.0` | C: `17.84 GB` free, D: `90.13 GB` free (caches & `.venv` isolated on `D:\QMLA\`)

---

## Phase Checklist

- [x] **Step 1.0**: D-drive cache isolation (`scripts/env.ps1`, `D:\QMLA\.cache\*`; root `uv.toml` omitted so `pyproject.toml` `[[tool.uv.index]]` is honored; enforced by `guard_engineering.py`)
- [x] **Step 1.1**: Packaging & GitHub CI/CD (`pyproject.toml`, `.github/workflows/*`, templates, Apache-2.0)
- [x] **Step 1.2**: Agent governance (`.agents/`), MADR ADRs (`0001`–`0005`), and technical specs (`docs/specs/`)
- [x] **Step 1.3**: Core `src/hyperdem/` modules (`config`, `dem`, `data`, `nn`, `artifacts`, `sinter`, `evaluation`, `cli`)
- [x] **Step 1.4**: Full unit + integration + Windows `spawn` test suite (`ruff`, `mypy`, `pytest`)
- [x] **Step 1.5**: Lock `uv.lock`, sync `--extra cu128 --extra baselines --group dev`, export `results/schemas/ledger.schema.json`, verify CUDA & all gates
- [ ] **Phase 2 (`v0.2.0`)**: Two-Stream GNN, Separation Theorem verification, and Day-1 RTX 4050 Go/No-Go Gate

---

## Verified Metrics Snapshot

- **Environment**: `.venv` Python `3.13.0`, `torch==2.11.0+cu128` (`cuda: True`, `NVIDIA GeForce RTX 4050 Laptop GPU`), `stim==1.16.0`, `sinter==1.16.0`, `pymatching==2.4.0`, `ldpc==2.4.1`, `stimbposd==0.2.0`, `safetensors==0.8.0`.
- **Quality Gates (all exit 0)**:
  - `uv run ruff check .` -> `All checks passed!`
  - `uv run ruff format --check .` -> `72 files already formatted`
  - `uv run mypy src` -> `Success: no issues found in 32 source files`
  - `uv run python scripts/verify_imports_dag.py` -> `OK` (`32 files`)
  - `uv run python scripts/verify_ledger.py` -> `OK` (`0 entries`)
  - `uv run pytest -vv` -> `56 passed in 11.83s` (52 unit + 4 integration including Windows `spawn` `sinter.collect` with `num_workers=1,2`)
- **Benchmarks**: *(No Phase-2 training or LER sweep runs executed yet; `results/ledger.jsonl` initialized empty.)*

---

## Open Blockers & Risks

- **Spec Review Gate**: `docs/specs/*.md` start at `status: DRAFT`; user review and lock (`DRAFT` -> `LOCKED`) required before Phase-2 implementation and Day-1 RTX 4050 sweeps.

---

## Exact Next Command & Entrypoint

```powershell
. .\scripts\env.ps1
uv run pytest
```
