# `hyperdem` Engineering Constitution

`hyperdem` is a pure-PyTorch, Windows-and-Linux native, DEM-native Two-Stream Bidirectional Tripartite GNN `sinter.Decoder` & `sinter.Sampler` for circuit-level qLDPC and hyperedge QEC.

---

## 1. Memento Bootloader (Read First Every Session)

At the start of every session or after context compaction, read:
1. `docs/STATE.md` — active milestone, verified metrics, blockers, and exact next command.
2. `docs/adr/INDEX.md` — accepted architectural choices and **rejected designs never to re-introduce**.
3. `docs/PLAN.md` — complete phased master plan.

---

## 2. Exact Local Commands (Strict D-Drive Isolation)

`C:` has limited space. **Always** dot-source `scripts/env.ps1` before running `uv`, `python`, `pytest`, `ruff`, `mypy`, or `pre-commit` so all caches, temp files, and `.venv` remain strictly on `D:\QMLA\`.

```powershell
. .\scripts\env.ps1
uv sync --locked --extra cu128 --extra baselines --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python scripts/verify_imports_dag.py
uv run python scripts/verify_ledger.py
uv run python scripts/check_state_freshness.py
uv run pytest
uv run pytest -m theorem
```

---

## 3. Non-Negotiable Engineering Invariants

1. **D-Drive Only**: Never write project source, `.venv`, checkpoints, datasets, or caches (`UV_CACHE_DIR`, `TEMP`, `TMP`, `HF_HOME`, `TORCH_HOME`) to `C:`.
2. **Acyclic Package DAG**: `src/hyperdem/` imports strictly follow `exceptions, config -> dem -> data & nn -> artifacts -> training & inference -> sinter -> evaluation -> cli`. `nn/` must NEVER import `training`, `sinter`, or `cli`.
3. **Pickle-Free & Provenance-Checked Artifacts**: Inference weights use `safetensors` + Pydantic `ArtifactManifest` with SHA-256 and canonical `dem_topology_sha256` / `dem_exact_sha256` verification. Never use `weights_only=False`.
4. **Sinter & Windows `spawn` Safety**: `HyperDemDecoder` / `HyperDemSoftSampler` must hold only picklable primitives in `__init__`; use `bitorder="little"` with explicit `count=num_dets`; enforce CPU `num_threads=1` on multi-worker pools and single-GPU guards on CUDA.
5. **Append-Only Truth & Spec Integrity**: `results/ledger.jsonl` is strictly append-only. Never modify `status: LOCKED` specs or `status: accepted`/`rejected` ADRs; create versioned amendments or superseding ADRs.
6. **Evidence-Only Reporting**: Only cite metrics, LERs, CIs, and speeds directly observed in executed logs or `results/ledger.jsonl`.

---

## 4. Three-Tier Operational Boundaries

- **Always Do**: Run `ruff`, `mypy src`, `verify_imports_dag.py`, and `pytest` after edits; update `docs/STATE.md` (`<= 200` lines) before finishing a milestone.
- **Ask First**: Modifying `status: LOCKED` specs in `docs/specs/`, changing `pyproject.toml` dependency bounds, or running multi-hour GPU sweeps on RTX 4050.
- **Never Do**: Edit/truncate `results/ledger.jsonl`, use `weights_only=False`, re-introduce designs listed as `rejected` in `docs/adr/INDEX.md`, or silently leak caches/temp files to `C:`.

---

## 5. Pointer Index

- `docs/specs/` — Model (`model-spec.md`), Theorem (`theorem-spec.md`), Benchmarks (`benchmark-protocol.md`), Gates (`go-no-go-gates.md`).
- `.agents/skills/` — Phase runbooks (`dem-compiler`, `autograd-kernels`, `training-resumption`, `sinter-benchmarking`, `github-release-ops`).
