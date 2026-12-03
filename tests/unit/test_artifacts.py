"""Unit tests for safetensors artifacts, header inspection, and DEM provenance."""

from __future__ import annotations

from pathlib import Path

import pytest
import stim

from hyperdem.artifacts import inspect_safetensors_header, load_artifact, save_artifact
from hyperdem.config import ModelConfig
from hyperdem.dem import CompiledDEM, compile_dem
from hyperdem.exceptions import CheckpointIntegrityError, DemCompatibilityError
from hyperdem.nn.models import build_model


@pytest.mark.unit
def test_artifact_save_load_roundtrip(tmp_path: Path, rsc_d3_compiled: CompiledDEM) -> None:
    cfg = ModelConfig(architecture="prior_baseline", hidden_detector_dim=16)
    model = build_model(cfg, rsc_d3_compiled)
    art_dir = tmp_path / "bundle"
    manifest = save_artifact(model, rsc_d3_compiled, art_dir, training_metadata={"step": 10})

    header = inspect_safetensors_header(art_dir / manifest.weights_file)
    assert header["dem_topology_sha256"] == rsc_d3_compiled.fingerprint.dem_topology_sha256
    assert header["architecture"] == "prior_baseline"

    loaded_model, loaded_manifest = load_artifact(art_dir, rsc_d3_compiled, compatibility="exact")
    assert loaded_manifest.weights_sha256 == manifest.weights_sha256
    assert loaded_model.config == cfg


@pytest.mark.unit
def test_artifact_tamper_rejected(rsc_d3_artifact: Path, rsc_d3_compiled: CompiledDEM) -> None:
    weights_file = rsc_d3_artifact / "model.safetensors"
    raw = bytearray(weights_file.read_bytes())
    raw[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw))

    with pytest.raises(CheckpointIntegrityError):
        load_artifact(rsc_d3_artifact, rsc_d3_compiled, compatibility="topology")


@pytest.mark.unit
def test_dem_compatibility_modes(rsc_d3_artifact: Path, rsc_d3_circuit: stim.Circuit) -> None:
    # Different noise probability, identical topology
    shifted_circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        rounds=3,
        distance=3,
        after_clifford_depolarization=0.008,
        before_measure_flip_probability=0.008,
        after_reset_flip_probability=0.008,
    )
    shifted_dem = compile_dem(shifted_circuit.detector_error_model(decompose_errors=False))

    # exact rejects noise shift, topology accepts it
    with pytest.raises(DemCompatibilityError):
        load_artifact(rsc_d3_artifact, shifted_dem, compatibility="exact")
    load_artifact(rsc_d3_artifact, shifted_dem, compatibility="topology")

    # Different topology with identical detector/observable counts rejected by topology
    alt_dem = stim.DetectorErrorModel(
        f"{rsc_d3_circuit.detector_error_model(decompose_errors=False)}\nerror(0.001) D0 D5\n"
    )
    alt_compiled = compile_dem(alt_dem)
    with pytest.raises(DemCompatibilityError):
        load_artifact(rsc_d3_artifact, alt_compiled, compatibility="topology")
    # dimensions_only accepts matching dimensions & loads weights
    load_artifact(rsc_d3_artifact, alt_compiled, compatibility="dimensions_only")
