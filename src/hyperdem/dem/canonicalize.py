"""Canonicalize Stim DetectorErrorModels and compute dual SHA-256 provenance digests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import stim


@dataclass(frozen=True, slots=True)
class CanonicalMechanism:
    """Deduplicated physical error mechanism extracted from a flattened Stim DEM."""

    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    probability: float


@dataclass(frozen=True, slots=True)
class DemFingerprint:
    """Canonical representation and dual provenance digests for a Stim DEM."""

    num_detectors: int
    num_observables: int
    mechanisms: tuple[CanonicalMechanism, ...]
    detector_coords: tuple[tuple[int, tuple[float, ...]], ...]
    dem_topology_sha256: str
    dem_exact_sha256: str


def combine_independent_xor_probs(p1: float, p2: float) -> float:
    """Combine probabilities of two independent identical-target mechanisms."""
    return p1 * (1.0 - p2) + p2 * (1.0 - p1)


def _sha256_json(obj: object) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def canonicalize_dem(dem: stim.DetectorErrorModel) -> DemFingerprint:
    """Flatten, canonicalize, XOR-merge, and hash a ``stim.DetectorErrorModel``.

    Produces two distinct SHA-256 digests:
    - ``dem_topology_sha256``: invariant to error probabilities, instruction ordering,
      ``REPEAT`` loops, ``shift_detectors``, tags, and coordinates.
    - ``dem_exact_sha256``: binds exact probabilities and rounded detector coordinates.
    """
    flat = dem.flattened()
    num_detectors = int(flat.num_detectors)
    num_observables = int(flat.num_observables)

    raw_coords = flat.get_detector_coordinates()
    coords_sorted = tuple(
        (int(det_id), tuple(round(float(c), 6) for c in coords))
        for det_id, coords in sorted(raw_coords.items())
    )

    merged: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}

    for inst in flat:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue

        det_parity: dict[int, int] = {}
        obs_parity: dict[int, int] = {}
        for target in inst.targets_copy():
            if target.is_separator():
                continue
            val = int(target.val)
            if target.is_relative_detector_id():
                det_parity[val] = det_parity.get(val, 0) ^ 1
            elif target.is_logical_observable_id():
                obs_parity[val] = obs_parity.get(val, 0) ^ 1

        dets = tuple(sorted(k for k, v in det_parity.items() if v == 1))
        obs = tuple(sorted(k for k, v in obs_parity.items() if v == 1))
        key = (dets, obs)
        if key in merged:
            merged[key] = combine_independent_xor_probs(merged[key], p)
        else:
            merged[key] = p

    mechanisms = tuple(
        CanonicalMechanism(detectors=dets, observables=obs, probability=merged[(dets, obs)])
        for dets, obs in sorted(merged.keys())
    )

    topo_payload = {
        "num_detectors": num_detectors,
        "num_observables": num_observables,
        "mechanisms": [[list(m.detectors), list(m.observables)] for m in mechanisms],
    }
    exact_payload = {
        "num_detectors": num_detectors,
        "num_observables": num_observables,
        "detector_coords": [[det_id, list(coords)] for det_id, coords in coords_sorted],
        "mechanisms": [
            [list(m.detectors), list(m.observables), f"{m.probability:.12g}"] for m in mechanisms
        ],
    }

    return DemFingerprint(
        num_detectors=num_detectors,
        num_observables=num_observables,
        mechanisms=mechanisms,
        detector_coords=coords_sorted,
        dem_topology_sha256=_sha256_json(topo_payload),
        dem_exact_sha256=_sha256_json(exact_payload),
    )
