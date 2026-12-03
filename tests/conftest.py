"""Shared pytest fixtures and Hypothesis profiles for hyperdem tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import stim
from hypothesis import settings

from hyperdem.artifacts.io import save_artifact
from hyperdem.config.schema import ModelConfig
from hyperdem.dem.graph import CompiledDEM, compile_dem
from hyperdem.nn.models.registry import build_model

settings.register_profile("ci", max_examples=50, derandomize=True, deadline=None)
settings.load_profile("ci")


@pytest.fixture(scope="session")
def rsc_d3_circuit() -> stim.Circuit:
    """Return deterministic distance-3 rotated surface code circuit."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        rounds=3,
        distance=3,
        after_clifford_depolarization=0.005,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.005,
    )


@pytest.fixture(scope="session")
def rsc_d3_dem(rsc_d3_circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Return un-decomposed detector error model for distance-3 surface code."""
    return rsc_d3_circuit.detector_error_model(decompose_errors=False)


@pytest.fixture(scope="session")
def rsc_d3_compiled(rsc_d3_dem: stim.DetectorErrorModel) -> CompiledDEM:
    """Return compiled tripartite DEM for distance-3 surface code."""
    return compile_dem(rsc_d3_dem)


@pytest.fixture
def rsc_d3_artifact(tmp_path: Path, rsc_d3_compiled: CompiledDEM) -> Path:
    """Save a small PriorBaselineDecoder artifact bundle and return its directory."""
    cfg = ModelConfig(architecture="prior_baseline", hidden_detector_dim=16)
    model = build_model(cfg, rsc_d3_compiled)
    art_dir = tmp_path / "rsc_d3_artifact"
    save_artifact(model, rsc_d3_compiled, art_dir, training_metadata={"seed": 42})
    return art_dir
