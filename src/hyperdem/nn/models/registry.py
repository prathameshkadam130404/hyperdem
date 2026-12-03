"""Architecture registry for safe config-driven model instantiation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from hyperdem.config.schema import ModelConfig
from hyperdem.nn.models.base import BaseNeuralDecoder

if TYPE_CHECKING:
    from hyperdem.dem.graph import CompiledDEM

ModelFactory = Callable[[ModelConfig, "CompiledDEM"], BaseNeuralDecoder]
MODEL_REGISTRY: dict[str, ModelFactory] = {}


def register_model(name: str) -> Callable[[type[BaseNeuralDecoder]], type[BaseNeuralDecoder]]:
    """Register a ``BaseNeuralDecoder`` subclass under ``name``."""

    def _decorator(cls: type[BaseNeuralDecoder]) -> type[BaseNeuralDecoder]:
        def _factory(config: ModelConfig, compiled_dem: CompiledDEM) -> BaseNeuralDecoder:
            return cls(config=config, compiled_dem=compiled_dem)  # type: ignore[call-arg]

        MODEL_REGISTRY[name] = _factory
        return cls

    return _decorator


def build_model(config: ModelConfig, compiled_dem: CompiledDEM) -> BaseNeuralDecoder:
    """Instantiate a registered decoder model from ``config`` and ``compiled_dem``."""
    arch = config.architecture
    if arch not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys())) or "<empty>"
        raise KeyError(f"Unknown architecture '{arch}'. Registered models: {available}")
    return MODEL_REGISTRY[arch](config, compiled_dem)
