"""hyperdem: Pure-PyTorch DEM-native neural QEC decoder for Stim & Sinter."""

from __future__ import annotations

import importlib.metadata

from hyperdem.config import DemCompatibilityMode, ExperimentConfig, ModelConfig
from hyperdem.dem import CompiledDEM, DemFingerprint, compile_dem
from hyperdem.sinter import HyperDemDecoder, HyperDemSoftSampler, sinter_decoders

try:
    __version__ = importlib.metadata.version("hyperdem")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.1"

__all__ = [
    "CompiledDEM",
    "DemCompatibilityMode",
    "DemFingerprint",
    "ExperimentConfig",
    "HyperDemDecoder",
    "HyperDemSoftSampler",
    "ModelConfig",
    "__version__",
    "compile_dem",
    "sinter_decoders",
]
