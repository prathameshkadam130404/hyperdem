"""Base contracts for hyperdem PyTorch neural decoder models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from hyperdem.config.schema import ModelConfig


@dataclass(frozen=True)
class DecoderOutput:
    """Structured output returned by all ``BaseNeuralDecoder`` models."""

    obs_logits: torch.Tensor
    fault_logits: torch.Tensor | None = None
    confidence: torch.Tensor | None = None


class BaseNeuralDecoder(nn.Module, ABC):
    """Abstract base class for all DEM-native neural QEC decoders."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self._config = config

    @property
    def config(self) -> ModelConfig:
        """Return immutable ``ModelConfig`` for this decoder."""
        return self._config

    @abstractmethod
    def forward(self, syndromes: torch.Tensor) -> DecoderOutput:
        """Decode float/uint8 syndrome tensor ``(B, num_detectors)`` into logical logits."""
        raise NotImplementedError
