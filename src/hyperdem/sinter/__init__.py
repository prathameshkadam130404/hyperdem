"""First-class Stim and Sinter decoder, soft sampler, and CLI plugin registry."""

from __future__ import annotations

from hyperdem.sinter.decoder import HyperDemCompiledDecoder, HyperDemDecoder
from hyperdem.sinter.registry import sinter_decoders
from hyperdem.sinter.sampler import HyperDemCompiledSampler, HyperDemSoftSampler

__all__ = [
    "HyperDemCompiledDecoder",
    "HyperDemCompiledSampler",
    "HyperDemDecoder",
    "HyperDemSoftSampler",
    "sinter_decoders",
]
