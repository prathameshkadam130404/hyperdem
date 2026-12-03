"""Little-endian Stim bit-packing and unpacking utilities with boundary guards."""

from __future__ import annotations

import numpy as np


def packed_byte_width(num_bits: int) -> int:
    """Return number of bytes required to pack ``num_bits`` in little-endian b8 order."""
    if num_bits < 0:
        raise ValueError(f"num_bits must be non-negative, got {num_bits}")
    return (num_bits + 7) // 8


def unpack_detection_events(packed: np.ndarray, num_detectors: int) -> np.ndarray:
    """Unpack little-endian Stim bit-packed detection events into ``(N, num_detectors)`` uint8."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D packed array, got shape {arr.shape}")
    expected_bytes = packed_byte_width(num_detectors)
    if arr.shape[1] != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} packed bytes for {num_detectors} detectors, "
            f"got {arr.shape[1]}"
        )
    num_shots = arr.shape[0]
    if num_shots == 0 or num_detectors == 0:
        return np.zeros((num_shots, num_detectors), dtype=np.uint8)
    return np.unpackbits(arr, axis=1, count=num_detectors, bitorder="little")


def pack_observable_predictions(predictions: np.ndarray, num_observables: int) -> np.ndarray:
    """Pack binary observable predictions ``(N, num_observables)`` into little-endian uint8."""
    arr = np.asarray(predictions, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D predictions array, got shape {arr.shape}")
    if arr.shape[1] != num_observables:
        raise ValueError(f"Expected {num_observables} observable columns, got {arr.shape[1]}")
    num_shots = arr.shape[0]
    obs_bytes = packed_byte_width(num_observables)
    if num_shots == 0 or num_observables == 0:
        return np.zeros((num_shots, obs_bytes), dtype=np.uint8)
    return np.packbits((arr != 0).astype(np.uint8, copy=False), axis=1, bitorder="little")


def nonzero_syndrome_mask(packed: np.ndarray) -> np.ndarray:
    """Return boolean mask ``(N,)`` identifying shots with at least one fired detector."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D packed array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if arr.shape[1] == 0:
        return np.zeros(arr.shape[0], dtype=bool)
    return np.any(arr != 0, axis=1)
