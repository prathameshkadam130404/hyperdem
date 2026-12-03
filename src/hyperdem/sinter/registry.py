"""Sinter CLI custom decoder registry hook."""

from __future__ import annotations

import os

import sinter

from hyperdem.sinter.decoder import HyperDemDecoder
from hyperdem.sinter.sampler import HyperDemSoftSampler


def sinter_decoders() -> dict[str, sinter.Decoder | sinter.Sampler]:
    """Expose ``hyperdem`` decoders to ``sinter collect --custom_decoders_module_function``.

    Reads ``HYPERDEM_ARTIFACT_DIR`` (and optional ``HYPERDEM_DEVICE``) from the
    environment when invoked from the Sinter CLI.
    """
    artifact_dir = os.environ.get("HYPERDEM_ARTIFACT_DIR", "")
    device = os.environ.get("HYPERDEM_DEVICE", "cpu")
    if not artifact_dir:
        raise ValueError(
            "Set HYPERDEM_ARTIFACT_DIR to an artifact directory before calling "
            "hyperdem:sinter_decoders via sinter CLI."
        )
    return {
        "hyperdem": HyperDemDecoder(artifact_dir=artifact_dir, device=device),
        "hyperdem_soft": HyperDemSoftSampler(artifact_dir=artifact_dir, device=device),
    }
