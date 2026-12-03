"""Pure-PyTorch neural decoder modules (strictly isolated from training/sinter/cli)."""

from __future__ import annotations

from hyperdem.nn.models.base import BaseNeuralDecoder, DecoderOutput
from hyperdem.nn.models.prior_baseline import PriorBaselineDecoder
from hyperdem.nn.models.registry import MODEL_REGISTRY, build_model, register_model

__all__ = [
    "MODEL_REGISTRY",
    "BaseNeuralDecoder",
    "DecoderOutput",
    "PriorBaselineDecoder",
    "build_model",
    "register_model",
]
