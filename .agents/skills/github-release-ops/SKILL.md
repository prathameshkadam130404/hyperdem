---
name: github-release-ops
description: >-
  Runbook for Conventional Commits, MADR ADRs, MkDocs strict validation, release-please,
  and PyPI OIDC Trusted Publishing.
---

# GitHub & Release Operations Runbook

1. Follow Conventional Commits (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).
2. Before cutting or tagging a release, run:
   - `. .\scripts\env.ps1`
   - `uv run ruff check .` and `uv run mypy src`
   - `uv run python scripts/verify_imports_dag.py`
   - `uv run python scripts/verify_ledger.py`
   - `uv run python scripts/check_state_freshness.py`
   - `uv run mkdocs build --strict`
   - `uv run pytest`
3. Let `release-please` cut the GitHub Release; `release.yml` chains `pypi-publish` via OIDC.
