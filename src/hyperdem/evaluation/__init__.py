"""Evaluation statistics, confidence intervals, and append-only ledger tracking."""

from __future__ import annotations

from hyperdem.evaluation.ledger import LedgerEntry, LedgerWriter
from hyperdem.evaluation.stats import (
    ErrorRateSummary,
    binomial_ci_clopper_pearson,
    binomial_ci_wilson,
    summarize_error_rate,
)

__all__ = [
    "ErrorRateSummary",
    "LedgerEntry",
    "LedgerWriter",
    "binomial_ci_clopper_pearson",
    "binomial_ci_wilson",
    "summarize_error_rate",
]
