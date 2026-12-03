# Contributing to `hyperdem`

## Local Development Setup (Windows D-Drive Isolation)

```powershell
# 1. Always isolate caches & TEMP onto D:\QMLA\.cache\ before running uv or python
. .\scripts\env.ps1

# 2. Sync development environment (choose cpu OR cu128)
uv sync --locked --extra cu128 --extra baselines --group dev
# For CPU-only machines:
# uv sync --locked --extra cpu --extra baselines --group dev

# 3. Verify quality gates and tests
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python scripts/verify_imports_dag.py
uv run pytest
```

## Engineering & Scientific Standards

- **Commits**: Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).
- **Acyclic Architecture**: `src/hyperdem/` obeys a strict one-way import DAG checked in CI (`scripts/verify_imports_dag.py`).
- **Immutable Records**: Never edit or truncate past rows in `results/ledger.jsonl`. Never mutate `status: LOCKED` specs or `status: accepted`/`rejected` ADRs; create a new versioned file or superseding ADR instead.
- **No Unverified Claims**: Only report benchmark numbers or theorem checks that were actually executed and logged in `results/ledger.jsonl`.

## AI / Coding-Agent Assisted Contributions

AI coding assistants are welcome provided every generated change:
1. Respects `AGENTS.md` and passes all local checks (`ruff`, `mypy`, `pytest`, import DAG, and ledger checks).
2. Discloses AI assistance clearly in the Pull Request description and confirms human review of numerical/QEC invariants.
