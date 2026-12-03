"""Exact Clopper-Pearson and Wilson confidence intervals for logical error rates."""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import binomtest


@dataclass(frozen=True, slots=True)
class ErrorRateSummary:
    """Summary of logical error rate and dual 95% binomial confidence intervals."""

    shots: int
    errors: int
    ler: float
    ci95_wilson: tuple[float, float]
    ci95_clopper_pearson: tuple[float, float]


def binomial_ci_wilson(
    errors: int,
    shots: int,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson score binomial confidence interval."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    if not (0 <= errors <= shots):
        raise ValueError(f"errors ({errors}) must satisfy 0 <= errors <= shots ({shots})")
    ci = binomtest(k=errors, n=shots).proportion_ci(
        confidence_level=confidence_level, method="wilson"
    )
    return float(ci.low), float(ci.high)


def binomial_ci_clopper_pearson(
    errors: int,
    shots: int,
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Compute exact Clopper-Pearson binomial confidence interval."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    if not (0 <= errors <= shots):
        raise ValueError(f"errors ({errors}) must satisfy 0 <= errors <= shots ({shots})")
    ci = binomtest(k=errors, n=shots).proportion_ci(
        confidence_level=confidence_level, method="exact"
    )
    return float(ci.low), float(ci.high)


def summarize_error_rate(errors: int, shots: int) -> ErrorRateSummary:
    """Return ``ErrorRateSummary`` with point LER and dual 95% confidence intervals."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    return ErrorRateSummary(
        shots=shots,
        errors=errors,
        ler=float(errors / shots),
        ci95_wilson=binomial_ci_wilson(errors, shots, confidence_level=0.95),
        ci95_clopper_pearson=binomial_ci_clopper_pearson(errors, shots, confidence_level=0.95),
    )
