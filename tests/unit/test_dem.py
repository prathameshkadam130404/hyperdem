"""Unit tests for canonical DEM hashing, XOR merging, and tripartite compilation."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from hyperdem.dem import build_node_features, canonicalize_dem, compile_dem


@pytest.mark.unit
def test_dem_canonicalization_invariances() -> None:
    dem1 = stim.DetectorErrorModel(
        """
        detector(0, 0, 0) D0
        error(0.01) D0 D1 L0
        error(0.02) D1 D2
        repeat 2 {
            error(0.005) D2 D3
            shift_detectors 1
        }
        """
    )
    dem2 = stim.DetectorErrorModel(
        """
        detector(0, 0, 0) D0
        error[my_tag](0.005) D3 D4
        error(0.02) D2 D1
        error(0.010000000000) L0 D1 D0
        error(0.005) D2 D3
        """
    )
    fp1 = canonicalize_dem(dem1)
    fp2 = canonicalize_dem(dem2)
    assert fp1.dem_topology_sha256 == fp2.dem_topology_sha256
    assert fp1.dem_exact_sha256 == fp2.dem_exact_sha256


@pytest.mark.unit
def test_dem_topology_vs_exact_hash_on_noise_shift() -> None:
    dem_a = stim.DetectorErrorModel("error(0.001) D0 D1 L0\nerror(0.002) D1 D2\n")
    dem_b = stim.DetectorErrorModel("error(0.005) D0 D1 L0\nerror(0.009) D1 D2\n")
    fp_a = canonicalize_dem(dem_a)
    fp_b = canonicalize_dem(dem_b)
    assert fp_a.dem_topology_sha256 == fp_b.dem_topology_sha256
    assert fp_a.dem_exact_sha256 != fp_b.dem_exact_sha256


@pytest.mark.unit
def test_dem_xor_merge_and_trivial_deg1_absorption() -> None:
    dem = stim.DetectorErrorModel(
        """
        error(0.1) D0
        error(0.2) D0
        error(0.05) D0 L0
        error(0.03) D0 D1 L0
        """
    )
    compiled = compile_dem(dem, absorb_trivial_deg1=True)
    # D0 (L=empty) absorbed (2 occurrences XORed: 0.1*(0.8) + 0.2*(0.9) = 0.26)
    assert compiled.num_absorbed_deg1 == 1
    # D0 L0 (L!=empty) MUST NOT be absorbed
    assert compiled.num_faults == 2
    assert compiled.det_self_bias[0] != 0.0
    assert compiled.det_self_bias[1] == 0.0

    # Check syndrome & observable parity algebra
    fault_vec = np.array([1, 1], dtype=np.uint8)
    syn = compiled.check_syndrome(fault_vec)
    obs = compiled.predict_observables(fault_vec)
    np.testing.assert_array_equal(syn, np.array([0, 1], dtype=np.uint8))
    np.testing.assert_array_equal(obs, np.array([0], dtype=np.uint8))


@pytest.mark.unit
def test_coordinate_free_vs_coord_features(rsc_d3_dem: stim.DetectorErrorModel) -> None:
    compiled = compile_dem(rsc_d3_dem)
    f_no_coord = build_node_features(compiled, include_coords=False)
    f_with_coord = build_node_features(compiled, include_coords=True)
    assert f_no_coord.detector_features.shape == (compiled.num_detectors, 3)
    assert f_with_coord.detector_features.shape == (compiled.num_detectors, 6)
    assert f_no_coord.fault_features.shape == (compiled.num_faults, 4)
    assert f_no_coord.observable_features.shape == (compiled.num_observables, 3)
