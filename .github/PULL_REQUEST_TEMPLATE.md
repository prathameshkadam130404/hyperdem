## Summary

<!-- Describe what changed and why. Reference the related issue, ADR, or spec. -->

Related Issue: #

## Verification Checklist

- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run mypy src` passes
- [ ] `uv run python scripts/verify_imports_dag.py` passes
- [ ] `uv run pytest` passes (including `tests/theorems/` if model/DEM logic changed)
- [ ] `docs/STATE.md` updated (`<= 200` lines)
- [ ] Any architectural or rejected-design change recorded in `docs/adr/`
- [ ] `results/ledger.jsonl` strictly append-only (verified by `scripts/verify_ledger.py`)
- [ ] No `weights_only=False` or raw `pickle` introduced
- [ ] AI assistance (if used) is disclosed below and all QEC/numerical invariants were verified

## AI Assistance Disclosure

- Used AI coding assistant: `Yes / No`
- Human-verified invariants & test outputs:
