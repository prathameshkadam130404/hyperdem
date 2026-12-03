"""Phase-1 differentiable prior-weighted baseline decoder model."""

from __future__ import annotations

import torch
from torch import nn

from hyperdem.config.schema import ModelConfig
from hyperdem.dem.graph import CompiledDEM
from hyperdem.nn.models.base import BaseNeuralDecoder, DecoderOutput
from hyperdem.nn.models.registry import register_model


@register_model("prior_baseline")
class PriorBaselineDecoder(BaseNeuralDecoder):
    """Lightweight differentiable baseline decoder conditioned on DEM topology.

    Serves as the verified Phase-1 architectural reference for artifact I/O,
    sinter contract tests, and CI smoke checks prior to Phase-2 Two-Stream
    Bidirectional Tripartite GNN kernels.
    """

    def __init__(self, config: ModelConfig, compiled_dem: CompiledDEM) -> None:
        super().__init__(config)
        self.num_detectors = compiled_dem.num_detectors
        self.num_observables = compiled_dem.num_observables
        self.num_faults = compiled_dem.num_faults

        self.register_buffer(
            "fault_llrs",
            torch.from_numpy(compiled_dem.fault_llrs.copy()).float(),
            persistent=False,
        )

        in_dim = max(self.num_detectors, 1)
        out_dim = max(self.num_observables, 1)
        hidden = max(config.hidden_detector_dim, 8)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        # Initialize output near strongly negative logit so all-zero syndromes predict 0 flip
        with torch.no_grad():
            last_linear = self.net[-1]
            if isinstance(last_linear, nn.Linear):
                last_linear.weight.zero_()
                last_linear.bias.fill_(-5.0)

    def forward(self, syndromes: torch.Tensor) -> DecoderOutput:
        """Predict observable logits ``(B, num_observables)`` from ``(B, num_detectors)``."""
        batch = syndromes.shape[0]
        if self.num_observables == 0:
            empty = torch.zeros((batch, 0), device=syndromes.device, dtype=torch.float32)
            conf = torch.full((batch,), float("inf"), device=syndromes.device, dtype=torch.float32)
            return DecoderOutput(obs_logits=empty, fault_logits=None, confidence=conf)

        x = (
            syndromes.float()
            if self.num_detectors > 0
            else torch.zeros((batch, 1), device=syndromes.device, dtype=torch.float32)
        )
        logits = self.net(x)[:, : self.num_observables]
        confidence = logits.abs().min(dim=1).values
        return DecoderOutput(obs_logits=logits, fault_logits=None, confidence=confidence)
