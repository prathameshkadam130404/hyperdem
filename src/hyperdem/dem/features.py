"""Static intrinsic and optional coordinate features for tripartite DEM nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hyperdem.dem.graph import CompiledDEM


@dataclass(frozen=True)
class DemStaticFeatures:
    """Static node feature matrices for Detectors, Faults, and Logical Observables."""

    detector_features: np.ndarray
    fault_features: np.ndarray
    observable_features: np.ndarray
    include_coords: bool


def _normalized_coords(compiled_dem: CompiledDEM) -> np.ndarray:
    num_det = compiled_dem.num_detectors
    raw = np.zeros((num_det, 3), dtype=np.float32)
    if num_det == 0:
        return raw
    coord_map = dict(compiled_dem.fingerprint.detector_coords)
    for d in range(num_det):
        c = coord_map.get(d, ())
        for idx in range(min(3, len(c))):
            raw[d, idx] = float(c[idx])
    mins = raw.min(axis=0, keepdims=True)
    spans = np.maximum(raw.max(axis=0, keepdims=True) - mins, 1.0)
    return np.asarray((raw - mins) / spans, dtype=np.float32)


def build_node_features(
    compiled_dem: CompiledDEM,
    *,
    include_coords: bool = False,
) -> DemStaticFeatures:
    """Construct static tripartite node features from a ``CompiledDEM``.

    By default (``include_coords=False``), emits strictly coordinate-free structural
    features suitable for zero-shot code/distance generalization.
    """
    num_det = compiled_dem.num_detectors
    num_faults = compiled_dem.num_faults
    num_obs = compiled_dem.num_observables

    det_deg = np.diff(compiled_dem.df_indptr).astype(np.float32)
    max_det_deg = max(float(det_deg.max()) if num_det > 0 else 1.0, 1.0)
    det_base = np.column_stack(
        [
            det_deg / max_det_deg,
            compiled_dem.det_self_bias.astype(np.float32),
            (compiled_dem.det_self_bias != 0.0).astype(np.float32),
        ]
    ).astype(np.float32)
    if include_coords:
        det_feats = np.concatenate([det_base, _normalized_coords(compiled_dem)], axis=1)
    else:
        det_feats = det_base

    fault_det_deg = np.diff(compiled_dem.fd_indptr).astype(np.float32)
    fault_obs_deg = np.diff(compiled_dem.fl_indptr).astype(np.float32)
    llrs = compiled_dem.fault_llrs.astype(np.float32)
    median_llr = float(np.median(llrs)) if num_faults > 0 else 0.0
    fault_feats = (
        np.column_stack(
            [
                llrs,
                llrs - median_llr,
                fault_det_deg / 4.0,
                (fault_obs_deg > 0).astype(np.float32),
            ]
        ).astype(np.float32)
        if num_faults > 0
        else np.zeros((0, 4), dtype=np.float32)
    )

    obs_deg = np.diff(compiled_dem.lf_indptr).astype(np.float32)
    mean_obs_llr = np.zeros(num_obs, dtype=np.float32)
    max_obs_llr = np.zeros(num_obs, dtype=np.float32)
    for l_idx in range(num_obs):
        start = int(compiled_dem.lf_indptr[l_idx])
        end = int(compiled_dem.lf_indptr[l_idx + 1])
        if end > start:
            nbr_llrs = llrs[compiled_dem.lf_indices[start:end]]
            mean_obs_llr[l_idx] = float(nbr_llrs.mean())
            max_obs_llr[l_idx] = float(nbr_llrs.max())
    obs_feats = (
        np.column_stack(
            [
                obs_deg / max(float(num_faults), 1.0),
                mean_obs_llr,
                max_obs_llr,
            ]
        ).astype(np.float32)
        if num_obs > 0
        else np.zeros((0, 3), dtype=np.float32)
    )

    return DemStaticFeatures(
        detector_features=det_feats,
        fault_features=fault_feats,
        observable_features=obs_feats,
        include_coords=include_coords,
    )
