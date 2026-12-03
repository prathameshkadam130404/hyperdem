"""Domain exceptions for hyperdem."""

from __future__ import annotations


class HyperDemError(Exception):
    """Base exception for all hyperdem errors."""


class ConfigValidationError(HyperDemError):
    """Raised when configuration loading or validation fails."""


class DemCompatibilityError(HyperDemError):
    """Raised when a runtime DEM fails provenance checks against a checkpoint."""


class CheckpointIntegrityError(HyperDemError):
    """Raised when artifact checksums, headers, or manifest fields fail verification."""


class LedgerIntegrityError(HyperDemError):
    """Raised when an append-only ledger operation violates integrity invariants."""
