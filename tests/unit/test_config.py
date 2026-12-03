"""Unit tests for frozen Pydantic configuration schemas and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hyperdem.config import (
    ExperimentConfig,
    ModelConfig,
    compute_config_hash,
    load_experiment_config,
)
from hyperdem.exceptions import ConfigValidationError


@pytest.mark.unit
def test_config_frozen_and_extra_forbid() -> None:
    cfg = ModelConfig()
    with pytest.raises(ValidationError):
        cfg.hidden_detector_dim = 64  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ModelConfig.model_validate({"unknown_field": 123})


@pytest.mark.unit
def test_config_hash_deterministic() -> None:
    c1 = ExperimentConfig(run_name="alpha", seed=7)
    c2 = ExperimentConfig(run_name="alpha", seed=7)
    c3 = ExperimentConfig(run_name="alpha", seed=8)
    assert compute_config_hash(c1) == compute_config_hash(c2)
    assert compute_config_hash(c1) != compute_config_hash(c3)


@pytest.mark.unit
def test_load_smoke_yaml() -> None:
    cfg = load_experiment_config(Path("configs/smoke/rsc_d3_smoke.yaml"))
    assert cfg.run_name == "rsc_d3_smoke"
    assert cfg.model.architecture == "prior_baseline"
    assert cfg.inference.device == "cpu"


@pytest.mark.unit
def test_load_missing_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError):
        load_experiment_config(tmp_path / "does_not_exist.yaml")
