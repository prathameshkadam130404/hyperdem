"""YAML loading and canonical SHA-256 hashing for configurations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from hyperdem.config.schema import ExperimentConfig
from hyperdem.exceptions import ConfigValidationError


def compute_config_hash(config: BaseModel) -> str:
    """Return deterministic SHA-256 hex digest of a Pydantic configuration."""
    payload = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load and strictly validate an ``ExperimentConfig`` from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Config file not found: {cfg_path}")
    try:
        raw: Any = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Invalid YAML in {cfg_path}: {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Expected mapping at top level of {cfg_path}")
    try:
        return ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(f"Config validation failed for {cfg_path}: {exc}") from exc
