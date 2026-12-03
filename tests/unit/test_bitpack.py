"""Unit and property-based bit-packing torture tests."""

from __future__ import annotations

import numpy as np
import pytest
import stim
from hypothesis import given
from hypothesis import strategies as st

from hyperdem.data.bitpack import (
    nonzero_syndrome_mask,
    pack_observable_predictions,
    packed_byte_width,
    unpack_detection_events,
)


@pytest.mark.unit
@pytest.mark.parametrize("num_dets", [0, 1, 7, 8, 9, 15, 16, 17])
@pytest.mark.parametrize("num_shots", [0, 1, 3, 128])
def test_bitpack_torture_widths(num_dets: int, num_shots: int) -> None:
    rng = np.random.default_rng(100 + num_dets * 17 + num_shots)
    raw = rng.integers(0, 2, size=(num_shots, num_dets), dtype=np.uint8)
    packed = pack_observable_predictions(raw, num_dets)
    assert packed.dtype == np.uint8
    assert packed.shape == (num_shots, packed_byte_width(num_dets))
    unpacked = unpack_detection_events(packed, num_dets)
    assert unpacked.shape == (num_shots, num_dets)
    np.testing.assert_array_equal(unpacked, raw)


@pytest.mark.unit
def test_bitpack_matches_stim_sample_bit_packed(rsc_d3_circuit: stim.Circuit) -> None:
    sampler = rsc_d3_circuit.compile_detector_sampler(seed=123)
    dets_packed, obs_packed = sampler.sample(shots=64, separate_observables=True, bit_packed=True)
    dets_unpacked = unpack_detection_events(dets_packed, rsc_d3_circuit.num_detectors)
    obs_unpacked = unpack_detection_events(obs_packed, rsc_d3_circuit.num_observables)

    sampler2 = rsc_d3_circuit.compile_detector_sampler(seed=123)
    dets_ref, obs_ref = sampler2.sample(shots=64, separate_observables=True)
    np.testing.assert_array_equal(dets_unpacked, dets_ref.astype(np.uint8))
    np.testing.assert_array_equal(obs_unpacked, obs_ref.astype(np.uint8))


@pytest.mark.unit
def test_nonzero_syndrome_mask() -> None:
    raw = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=np.uint8)
    packed = np.packbits(raw, axis=1, bitorder="little")
    mask = nonzero_syndrome_mask(packed)
    np.testing.assert_array_equal(mask, np.array([False, True, False, True]))


@pytest.mark.unit
@given(
    num_shots=st.integers(min_value=0, max_value=32),
    num_bits=st.integers(min_value=0, max_value=35),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_bitpack_roundtrip(num_shots: int, num_bits: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(num_shots, num_bits), dtype=np.uint8)
    packed = pack_observable_predictions(bits, num_bits)
    restored = unpack_detection_events(packed, num_bits)
    np.testing.assert_array_equal(restored, bits)
