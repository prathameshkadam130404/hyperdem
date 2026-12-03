"""Spawn-safe streaming Stim DEM sampler with optional fault-level ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import stim

from hyperdem.data.seeding import SeedBank

if TYPE_CHECKING:
    from hyperdem.dem.graph import CompiledDEM


@dataclass(frozen=True)
class ShotBatch:
    """A sampled batch of syndromes, logical observables, and optional fault vectors."""

    syndromes: np.ndarray
    observables: np.ndarray
    faults: np.ndarray | None = None


class StreamingDemSampler:
    """Lazy, Windows-spawn-safe streaming sampler over a Stim DEM.

    Does not instantiate non-picklable C++ Stim sampler objects during ``__init__``;
    instead builds them lazily per worker with domain-separated ``SeedBank`` seeds.
    """

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        *,
        seed: int = 42,
        domain: str = "train",
        worker_id: int = 0,
    ) -> None:
        self._dem_str = str(dem)
        self._seed = seed
        self._domain = domain
        self._worker_id = worker_id
        self._sampler: stim.CompiledDemSampler | None = None

    def _ensure_sampler(self) -> stim.CompiledDemSampler:
        if self._sampler is None:
            dem_obj = stim.DetectorErrorModel(self._dem_str)
            worker_seed = SeedBank(self._seed).spawn_int(self._domain, index=self._worker_id)
            self._sampler = dem_obj.compile_sampler(seed=worker_seed)
        return self._sampler

    def sample(self, batch_size: int, *, return_errors: bool = True) -> ShotBatch:
        """Sample ``batch_size`` shots online from the Stim DEM."""
        sampler = self._ensure_sampler()
        det_data, obs_data, err_data = sampler.sample(
            shots=batch_size,
            return_errors=return_errors,
        )
        return ShotBatch(
            syndromes=det_data.astype(np.uint8, copy=False),
            observables=obs_data.astype(np.uint8, copy=False),
            faults=err_data.astype(np.uint8, copy=False) if err_data is not None else None,
        )


def sample_log_uniform_probabilities(
    compiled_dem: CompiledDEM,
    *,
    p_min: float,
    p_max: float,
    rng: np.random.Generator,
) -> float:
    """Draw a log-uniform noise scale factor centered on ``[p_min, p_max]``."""
    _ = compiled_dem
    log_p = float(rng.uniform(np.log(p_min), np.log(p_max)))
    return float(np.exp(log_p))
