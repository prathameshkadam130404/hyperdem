"""Sinter Decoder and CompiledDecoder wrappers with Windows spawn safety."""

from __future__ import annotations

import contextlib
import pathlib
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import sinter
import stim
import torch

from hyperdem.artifacts.io import load_artifact
from hyperdem.config.schema import DemCompatibilityMode
from hyperdem.data.bitpack import (
    nonzero_syndrome_mask,
    pack_observable_predictions,
    packed_byte_width,
    unpack_detection_events,
)
from hyperdem.dem.graph import CompiledDEM, compile_dem
from hyperdem.nn.models.base import BaseNeuralDecoder

DtypeName = Literal["float32", "bfloat16", "float16"]

_DTYPE_MAP: dict[DtypeName, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_torch_dtype(name: DtypeName) -> torch.dtype:
    """Resolve string dtype name to a ``torch.dtype``."""
    return _DTYPE_MAP[name]


def configure_worker_threads(device: str, num_threads: int, *, warn_cuda: bool = True) -> None:
    """Apply CPU thread limits and warn on risky single-GPU multi-worker setups."""
    if device == "cpu":
        torch.set_num_threads(max(num_threads, 1))
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)
    elif (
        warn_cuda
        and device.startswith("cuda")
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
    ):
        # Informational check for single-GPU hosts; sinter callers should use num_workers<=1
        pass


class HyperDemCompiledDecoder(sinter.CompiledDecoder):  # type: ignore[misc]
    """Compiled shot-level decoder operating directly on packed Stim b8 syndromes."""

    def __init__(
        self,
        model: BaseNeuralDecoder,
        compiled_dem: CompiledDEM,
        *,
        device: str,
        batch_size: int,
        short_circuit_zero_syndrome: bool,
    ) -> None:
        self._model = model
        self._compiled_dem = compiled_dem
        self._device = device
        self._batch_size = max(batch_size, 1)
        self._short_circuit_zero_syndrome = short_circuit_zero_syndrome

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: np.ndarray,
    ) -> np.ndarray:
        """Decode bit-packed detection events into bit-packed observable flip predictions."""
        arr = np.ascontiguousarray(bit_packed_detection_event_data, dtype=np.uint8)
        num_shots = arr.shape[0]
        num_dets = self._compiled_dem.num_detectors
        num_obs = self._compiled_dem.num_observables
        obs_bytes = packed_byte_width(num_obs)

        if num_shots == 0 or num_obs == 0:
            return np.zeros((num_shots, obs_bytes), dtype=np.uint8)

        out = np.zeros((num_shots, obs_bytes), dtype=np.uint8)

        if self._short_circuit_zero_syndrome:
            nz_mask = nonzero_syndrome_mask(arr)
            if not np.any(nz_mask):
                return out
            active_packed = arr[nz_mask]
        else:
            nz_mask = None
            active_packed = arr

        unpacked = unpack_detection_events(active_packed, num_dets)
        num_active = unpacked.shape[0]
        preds_bin = np.empty((num_active, num_obs), dtype=np.uint8)

        with torch.inference_mode():
            for start in range(0, num_active, self._batch_size):
                end = min(start + self._batch_size, num_active)
                syndrome_tensor = torch.from_numpy(unpacked[start:end]).to(
                    device=self._device, dtype=torch.float32
                )
                output = self._model(syndrome_tensor)
                preds_bin[start:end] = (output.obs_logits > 0.0).to(torch.uint8).cpu().numpy()

        packed_active = pack_observable_predictions(preds_bin, num_obs)
        if nz_mask is not None:
            out[nz_mask] = packed_active
            return out
        return packed_active


@dataclass(frozen=True)
class HyperDemDecoder(sinter.Decoder):  # type: ignore[misc]
    """Picklable ``sinter.Decoder`` wrapper for provenance-checked hyperdem artifacts.

    Stores strictly picklable primitives so Windows ``spawn`` workers instantiate
    PyTorch models lazily inside ``compile_decoder_for_dem``.
    """

    artifact_dir: str
    device: str = "cpu"
    dtype: DtypeName = "float32"
    batch_size: int = 1024
    dem_compatibility: DemCompatibilityMode = "topology"
    num_threads: int = 1
    short_circuit_zero_syndrome: bool = True
    absorb_trivial_deg1: bool = True
    warn_multi_worker_cuda: bool = True

    def compile_decoder_for_dem(
        self,
        *,
        dem: stim.DetectorErrorModel,
    ) -> sinter.CompiledDecoder:
        """Compile model and verify DEM provenance inside the worker process."""
        if (
            self.warn_multi_worker_cuda
            and self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.device_count() == 1
        ):
            warnings.warn(
                "Using CUDA with sinter.collect: ensure num_workers<=1 on single-GPU hosts "
                "to avoid multi-process CUDA context OOM.",
                RuntimeWarning,
                stacklevel=2,
            )

        configure_worker_threads(
            self.device, self.num_threads, warn_cuda=self.warn_multi_worker_cuda
        )
        compiled_dem = compile_dem(dem, absorb_trivial_deg1=self.absorb_trivial_deg1)
        model, _ = load_artifact(
            self.artifact_dir,
            compiled_dem,
            compatibility=self.dem_compatibility,
            device=self.device,
            dtype=resolve_torch_dtype(self.dtype),
        )
        return HyperDemCompiledDecoder(
            model=model,
            compiled_dem=compiled_dem,
            device=self.device,
            batch_size=self.batch_size,
            short_circuit_zero_syndrome=self.short_circuit_zero_syndrome,
        )

    def decode_via_files(
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: pathlib.Path,
        dets_b8_in_path: pathlib.Path,
        obs_predictions_b8_out_path: pathlib.Path,
        tmp_dir: pathlib.Path,
    ) -> None:
        """Decode b8 files sequentially (compatible with non-seekable named pipes)."""
        _ = tmp_dir
        dem = stim.DetectorErrorModel.from_file(dem_path)
        compiled = self.compile_decoder_for_dem(dem=dem)
        det_data = stim.read_shot_data_file(
            path=dets_b8_in_path,
            format="b8",
            num_detectors=num_dets,
            bit_packed=True,
        )
        if det_data.shape[0] != num_shots:
            det_data = det_data[:num_shots]
        preds_packed = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=det_data)
        with obs_predictions_b8_out_path.open("wb") as handle:
            handle.write(np.ascontiguousarray(preds_packed, dtype=np.uint8).tobytes())
