"""Compile canonical Stim DEMs into intact correlated tripartite graph structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from hyperdem.dem.canonicalize import (
    DemFingerprint,
    canonicalize_dem,
    combine_independent_xor_probs,
)

if TYPE_CHECKING:
    import stim

_EPS_PROB = 1e-12


def _prob_to_llr(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, _EPS_PROB, 1.0 - _EPS_PROB)
    return np.asarray(np.log((1.0 - clipped) / clipped), dtype=np.float32)


def _build_csr(
    num_rows: int,
    row_indices: np.ndarray,
    col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if row_indices.size == 0:
        return np.zeros(num_rows + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.lexsort((col_indices, row_indices))
    rows_sorted = row_indices[order]
    cols_sorted = col_indices[order].astype(np.int64, copy=False)
    counts = np.bincount(rows_sorted, minlength=num_rows)
    indptr = np.empty(num_rows + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return indptr, cols_sorted


@dataclass(frozen=True)
class CompiledDEM:
    """Immutable compiled intact correlated tripartite DEM representation."""

    num_detectors: int
    num_observables: int
    num_faults: int
    num_absorbed_deg1: int
    fingerprint: DemFingerprint
    fault_probs: np.ndarray
    fault_llrs: np.ndarray
    det_self_bias: np.ndarray
    df_edge_det: np.ndarray
    df_edge_fault: np.ndarray
    fl_edge_fault: np.ndarray
    fl_edge_obs: np.ndarray
    df_indptr: np.ndarray
    df_indices: np.ndarray
    fd_indptr: np.ndarray
    fd_indices: np.ndarray
    fl_indptr: np.ndarray
    fl_indices: np.ndarray
    lf_indptr: np.ndarray
    lf_indices: np.ndarray

    def check_syndrome(self, fault_bits: np.ndarray) -> np.ndarray:
        """Compute syndrome ``H @ fault_bits mod 2`` for ``fault_bits`` of shape ``(..., N)``."""
        bits = np.asarray(fault_bits, dtype=np.int64)
        single = bits.ndim == 1
        if single:
            bits = bits[None, :]
        batch = bits.shape[0]
        out = np.zeros((batch, self.num_detectors), dtype=np.uint8)
        if self.df_edge_det.size > 0:
            contrib = bits[:, self.df_edge_fault]
            for b in range(batch):
                parity = np.bincount(
                    self.df_edge_det,
                    weights=contrib[b],
                    minlength=self.num_detectors,
                ).astype(np.int64)
                out[b] = (parity & 1).astype(np.uint8)
        return out[0] if single else out

    def predict_observables(self, fault_bits: np.ndarray) -> np.ndarray:
        """Compute logical flips ``L @ fault_bits mod 2`` for ``(..., N)`` arrays."""
        bits = np.asarray(fault_bits, dtype=np.int64)
        single = bits.ndim == 1
        if single:
            bits = bits[None, :]
        batch = bits.shape[0]
        out = np.zeros((batch, self.num_observables), dtype=np.uint8)
        if self.fl_edge_obs.size > 0 and self.num_observables > 0:
            contrib = bits[:, self.fl_edge_fault]
            for b in range(batch):
                parity = np.bincount(
                    self.fl_edge_obs,
                    weights=contrib[b],
                    minlength=self.num_observables,
                ).astype(np.int64)
                out[b] = (parity & 1).astype(np.uint8)
        return out[0] if single else out


def compile_dem(
    dem: stim.DetectorErrorModel,
    *,
    absorb_trivial_deg1: bool = True,
) -> CompiledDEM:
    """Compile a ``stim.DetectorErrorModel`` into an intact correlated tripartite graph.

    Never splits X and Z CSS sectors. Optionally performs strictly lossless absorption
    of degree-1 fault mechanisms that have an empty observable mask (``L_k = empty``)
    into per-detector prior biases.
    """
    fp = canonicalize_dem(dem)
    num_det = fp.num_detectors
    num_obs = fp.num_observables

    det_deg1_prob = np.zeros(num_det, dtype=np.float64)
    has_deg1_absorbed = np.zeros(num_det, dtype=bool)
    num_absorbed = 0

    kept_probs: list[float] = []
    df_det_list: list[int] = []
    df_fault_list: list[int] = []
    fl_fault_list: list[int] = []
    fl_obs_list: list[int] = []

    for mech in fp.mechanisms:
        if len(mech.detectors) == 0 and len(mech.observables) == 0:
            continue
        if absorb_trivial_deg1 and len(mech.detectors) == 1 and len(mech.observables) == 0:
            d = mech.detectors[0]
            if has_deg1_absorbed[d]:
                det_deg1_prob[d] = combine_independent_xor_probs(
                    float(det_deg1_prob[d]), mech.probability
                )
            else:
                det_deg1_prob[d] = mech.probability
                has_deg1_absorbed[d] = True
            num_absorbed += 1
            continue

        f_idx = len(kept_probs)
        kept_probs.append(mech.probability)
        for d in mech.detectors:
            df_det_list.append(d)
            df_fault_list.append(f_idx)
        for obs in mech.observables:
            fl_fault_list.append(f_idx)
            fl_obs_list.append(obs)

    num_faults = len(kept_probs)
    fault_probs = np.asarray(kept_probs, dtype=np.float64)
    fault_llrs = _prob_to_llr(fault_probs) if num_faults > 0 else np.zeros(0, dtype=np.float32)

    det_self_bias = np.zeros(num_det, dtype=np.float32)
    if np.any(has_deg1_absorbed):
        det_self_bias[has_deg1_absorbed] = _prob_to_llr(det_deg1_prob[has_deg1_absorbed])

    df_edge_det = np.asarray(df_det_list, dtype=np.int64)
    df_edge_fault = np.asarray(df_fault_list, dtype=np.int64)
    fl_edge_fault = np.asarray(fl_fault_list, dtype=np.int64)
    fl_edge_obs = np.asarray(fl_obs_list, dtype=np.int64)

    df_indptr, df_indices = _build_csr(num_det, df_edge_det, df_edge_fault)
    fd_indptr, fd_indices = _build_csr(num_faults, df_edge_fault, df_edge_det)
    fl_indptr, fl_indices = _build_csr(num_faults, fl_edge_fault, fl_edge_obs)
    lf_indptr, lf_indices = _build_csr(num_obs, fl_edge_obs, fl_edge_fault)

    return CompiledDEM(
        num_detectors=num_det,
        num_observables=num_obs,
        num_faults=num_faults,
        num_absorbed_deg1=num_absorbed,
        fingerprint=fp,
        fault_probs=fault_probs,
        fault_llrs=fault_llrs,
        det_self_bias=det_self_bias,
        df_edge_det=df_edge_det,
        df_edge_fault=df_edge_fault,
        fl_edge_fault=fl_edge_fault,
        fl_edge_obs=fl_edge_obs,
        df_indptr=df_indptr,
        df_indices=df_indices,
        fd_indptr=fd_indptr,
        fd_indices=fd_indices,
        fl_indptr=fl_indptr,
        fl_indices=fl_indices,
        lf_indptr=lf_indptr,
        lf_indices=lf_indices,
    )
