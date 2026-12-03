"""Frozen Pydantic v2 configuration schemas for hyperdem."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DemCompatibilityMode = Literal["exact", "topology", "dimensions_only", "none"]


class ModelConfig(BaseModel):
    """Neural decoder architecture hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    architecture: str = Field(default="prior_baseline", min_length=1)
    hidden_detector_dim: int = Field(default=32, ge=1)
    hidden_fault_dim: int = Field(default=16, ge=1)
    hidden_obs_dim: int = Field(default=16, ge=1)
    min_sum_dim: int = Field(default=2, ge=1)
    num_iterations: int = Field(default=6, ge=1)
    include_coords: bool = False
    absorb_trivial_deg1: bool = True


class TrainConfig(BaseModel):
    """Training loop and numerical precision hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: int = Field(default=256, ge=1)
    max_steps: int = Field(default=1000, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    amp_bf16: bool = True
    grad_checkpointing: bool = True
    fault_loss_weight: float = Field(default=0.5, ge=0.0)
    p_min: float = Field(default=5e-4, gt=0.0, lt=0.5)
    p_max: float = Field(default=1e-2, gt=0.0, lt=0.5)


class InferenceConfig(BaseModel):
    """Runtime inference and Sinter compatibility configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str = Field(default="cpu", min_length=1)
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    batch_size: int = Field(default=1024, ge=1)
    dem_compatibility: DemCompatibilityMode = "topology"
    num_threads: int = Field(default=1, ge=1)
    short_circuit_zero_syndrome: bool = True


class TriageConfig(BaseModel):
    """Two-stage confidence-gated batched triage configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    stage1_iterations: int = Field(default=4, ge=1)
    confidence_threshold: float = Field(default=2.0, ge=0.0)


class ExperimentConfig(BaseModel):
    """Top-level reproducible experiment specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str = Field(default="hyperdem_run", min_length=1)
    seed: int = Field(default=42, ge=0)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
