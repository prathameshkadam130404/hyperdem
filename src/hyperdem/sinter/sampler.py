"""Sinter Sampler wrapper supporting confidence-gated soft post-selection Pareto sweeps."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import sinter
import torch

from hyperdem.artifacts.io import load_artifact
from hyperdem.config.schema import DemCompatibilityMode
from hyperdem.data.bitpack import pack_observable_predictions, unpack_detection_events
from hyperdem.dem.graph import CompiledDEM, compile_dem
from hyperdem.nn.models.base import BaseNeuralDecoder
from hyperdem.sinter.decoder import DtypeName, configure_worker_threads, resolve_torch_dtype


class HyperDemCompiledSampler(sinter.CompiledSampler):  # type: ignore[misc]
    """Compiled soft-output sampler tracking discards and confidence-bin histograms."""

    def __init__(
        self,
        task: sinter.Task,
        model: BaseNeuralDecoder,
        compiled_dem: CompiledDEM,
        *,
        device: str,
        batch_size: int,
        confidence_threshold: float,
        num_confidence_bins: int,
    ) -> None:
        self._task = task
        self._model = model
        self._compiled_dem = compiled_dem
        self._device = device
        self._batch_size = max(batch_size, 1)
        self._confidence_threshold = confidence_threshold
        self._num_bins = max(num_confidence_bins, 1)

        if task.circuit is not None:
            self._det_sampler = task.circuit.compile_detector_sampler()
            self._dem_sampler = None
        else:
            self._det_sampler = None
            dem = task.detector_error_model
            if dem is None:
                raise ValueError("Task missing detector_error_model for DEM sampling.")
            self._dem_sampler = dem.compile_sampler()

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        """Sample shots, score confidence, apply post-selection, and record stats."""
        t0 = time.perf_counter()
        shots = max(int(suggested_shots), 1)

        if self._det_sampler is not None:
            dets_packed, obs_packed = self._det_sampler.sample(
                shots=shots,
                separate_observables=True,
                bit_packed=True,
            )
        else:
            if self._dem_sampler is None:
                raise RuntimeError("DEM sampler uninitialized.")
            dets_unpacked, obs_unpacked, _ = self._dem_sampler.sample(
                shots=shots, return_errors=False
            )
            dets_packed = np.packbits(dets_unpacked, axis=1, bitorder="little")
            obs_packed = pack_observable_predictions(
                obs_unpacked.astype(np.uint8), self._compiled_dem.num_observables
            )

        discards = 0
        keep_mask = np.ones(shots, dtype=bool)
        if self._task.postselection_mask is not None and dets_packed.shape[1] > 0:
            ps_mask = np.asarray(self._task.postselection_mask, dtype=np.uint8)
            bad = np.any((dets_packed & ps_mask) != 0, axis=1)
            discards += int(np.sum(bad))
            keep_mask &= ~bad

        kept_dets_packed = dets_packed[keep_mask]
        kept_obs_packed = obs_packed[keep_mask]
        num_kept = kept_dets_packed.shape[0]
        num_obs = self._compiled_dem.num_observables
        num_dets = self._compiled_dem.num_detectors

        errors = 0
        counts: Counter[str] = Counter()

        if num_kept > 0:
            unpacked_dets = unpack_detection_events(kept_dets_packed, num_dets)
            logits_all = np.empty((num_kept, num_obs), dtype=np.float32)
            conf_all = np.empty(num_kept, dtype=np.float32)

            with torch.inference_mode():
                for start in range(0, num_kept, self._batch_size):
                    end = min(start + self._batch_size, num_kept)
                    x = torch.from_numpy(unpacked_dets[start:end]).to(
                        device=self._device, dtype=torch.float32
                    )
                    out = self._model(x)
                    logits_all[start:end] = out.obs_logits.float().cpu().numpy()
                    if out.confidence is not None:
                        conf_all[start:end] = out.confidence.float().cpu().numpy()
                    elif num_obs > 0:
                        conf_all[start:end] = np.min(np.abs(logits_all[start:end]), axis=1)
                    else:
                        conf_all[start:end] = np.inf

            preds_bin = (logits_all > 0.0).astype(np.uint8)
            actual_obs = unpack_detection_events(kept_obs_packed, num_obs)
            mismatch = (
                preds_bin != actual_obs if num_obs > 0 else np.zeros((num_kept, 0), dtype=bool)
            )

            if self._task.postselected_observables_mask is not None and num_obs > 0:
                ps_obs = unpack_detection_events(
                    self._task.postselected_observables_mask[None, :], num_obs
                )[0].astype(bool)
                obs_bad = np.any(mismatch[:, ps_obs], axis=1)
            else:
                obs_bad = np.zeros(num_kept, dtype=bool)

            conf_bad = conf_all < self._confidence_threshold
            discard_kept = obs_bad | conf_bad
            discards += int(np.sum(discard_kept))

            valid = ~discard_kept
            frame_err = np.any(mismatch, axis=1) if num_obs > 0 else np.zeros(num_kept, dtype=bool)
            errors = int(np.sum(frame_err[valid]))

            # Populate confidence-bin Pareto histograms over non-postselected shots
            hist_mask = ~obs_bad
            if np.any(hist_mask):
                finite_conf = np.clip(conf_all[hist_mask], 0.0, 10.0)
                bin_idx = np.minimum(
                    (finite_conf / 10.0 * self._num_bins).astype(np.int64),
                    self._num_bins - 1,
                )
                hist_err = frame_err[hist_mask]
                for b in range(self._num_bins):
                    in_b = bin_idx == b
                    n_b = int(np.sum(in_b))
                    if n_b > 0:
                        counts[f"N_b{b}"] += n_b
                        e_b = int(np.sum(hist_err[in_b]))
                        if e_b > 0:
                            counts[f"E_b{b}"] += e_b

        elapsed = time.perf_counter() - t0
        return sinter.AnonTaskStats(
            shots=shots,
            errors=errors,
            discards=discards,
            seconds=elapsed,
            custom_counts=counts,
        )


@dataclass(frozen=True)
class HyperDemSoftSampler(sinter.Sampler):  # type: ignore[misc]
    """Picklable ``sinter.Sampler`` emitting soft confidence-gated discards and histograms."""

    artifact_dir: str
    confidence_threshold: float = 0.0
    device: str = "cpu"
    dtype: DtypeName = "float32"
    batch_size: int = 1024
    dem_compatibility: DemCompatibilityMode = "topology"
    num_threads: int = 1
    absorb_trivial_deg1: bool = True
    num_confidence_bins: int = 10

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        """Build a task-bound compiled soft sampler inside the worker."""
        configure_worker_threads(self.device, self.num_threads, warn_cuda=False)
        if task.detector_error_model is not None:
            dem = task.detector_error_model
        elif task.circuit is not None:
            dem = task.circuit.detector_error_model(decompose_errors=False)
        else:
            raise ValueError("Task must provide either circuit or detector_error_model.")

        compiled_dem = compile_dem(dem, absorb_trivial_deg1=self.absorb_trivial_deg1)
        model, _ = load_artifact(
            self.artifact_dir,
            compiled_dem,
            compatibility=self.dem_compatibility,
            device=self.device,
            dtype=resolve_torch_dtype(self.dtype),
        )
        return HyperDemCompiledSampler(
            task=task,
            model=model,
            compiled_dem=compiled_dem,
            device=self.device,
            batch_size=self.batch_size,
            confidence_threshold=self.confidence_threshold,
            num_confidence_bins=self.num_confidence_bins,
        )
