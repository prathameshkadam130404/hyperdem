"""Unit tests for Clopper-Pearson / Wilson CIs and append-only ledger writer."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperdem.evaluation import (
    LedgerEntry,
    LedgerWriter,
    binomial_ci_clopper_pearson,
    binomial_ci_wilson,
    summarize_error_rate,
)


@pytest.mark.unit
def test_binomial_cis_zero_and_nonzero_errors() -> None:
    w_zero = binomial_ci_wilson(0, 1000)
    cp_zero = binomial_ci_clopper_pearson(0, 1000)
    assert w_zero[0] == 0.0
    assert 0.0 < w_zero[1] < 0.01
    assert cp_zero[0] == 0.0
    assert 0.0 < cp_zero[1] < 0.01

    summary = summarize_error_rate(25, 1000)
    assert summary.ler == pytest.approx(0.025)
    assert summary.ci95_clopper_pearson[0] <= summary.ler <= summary.ci95_clopper_pearson[1]
    assert summary.ci95_wilson[0] <= summary.ler <= summary.ci95_wilson[1]


@pytest.mark.unit
def test_ledger_writer_append_only(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    writer = LedgerWriter(ledger)
    e1 = LedgerEntry(
        run_id="run_001",
        timestamp_utc="2026-12-03T00:00:00Z",
        kind="baseline",
        git_sha="abc1234",
        git_dirty=False,
        config_hash="sha256:aaa",
        dem_hash="sha256:bbb",
        seed=42,
        shots=1000,
        errors=10,
        ler=0.01,
    )
    e2 = e1.model_copy(update={"run_id": "run_002", "errors": 5, "ler": 0.005})
    writer.append(e1)
    writer.append(e2)

    rows = ledger.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    assert LedgerEntry.model_validate_json(rows[0]).run_id == "run_001"
    assert LedgerEntry.model_validate_json(rows[1]).run_id == "run_002"
