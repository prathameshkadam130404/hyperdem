---
status: accepted
date: 2026-12-03
decision-makers:
  - Prathamesh Kadam
---

# ADR-0002: Dual `sinter.Decoder` + `sinter.Sampler` Interface & Dual DEM SHA-256 Provenance

## Context and Problem Statement

`sinter.CompiledDecoder.decode_shots_bit_packed` returns only hard packed `uint8` predictions with no channel for confidence scores or post-selection discards. Additionally, naive `sha256(str(dem))` breaks under `REPEAT`, `shift_detectors`, float formatting, and Stim tags, and Windows `multiprocessing` (`spawn`) breaks unpicklable CUDA/module objects.

## Decision Drivers

- Drop-in compatibility with `sinter.collect(..., custom_decoders=...)` and CLI `--custom_decoders_module_function`.
- Support calibrated soft-output Pareto post-selection curves in `sinter`.
- Guarantee Windows `spawn` picklability and fail-fast DEM provenance verification.

## Considered Options

- `sinter.Decoder` only (loses soft post-selection Pareto sweeps).
- **Dual `HyperDemDecoder(sinter.Decoder)` + `HyperDemSoftSampler(sinter.Sampler)`** with frozen primitive dataclasses and dual canonical DEM SHA-256 (`dem_topology_sha256`, `dem_exact_sha256`).

## Decision Outcome

Chosen option: **Dual `sinter` interface + dual canonical DEM provenance + explicit `decode_via_files` fallback**.

### Consequences

- `HyperDemDecoder` plugs cleanly alongside `pymatching` and `stimbposd`; `HyperDemSoftSampler` exports confidence-bin `custom_counts` and `discards`.
- Single-GPU CUDA guard and CPU `torch.set_num_threads(1)` prevent worker contention on Windows `spawn`.

## Confirmation

Verified by `tests/unit/test_dem.py`, `tests/unit/test_bitpack.py`, and `tests/integration/test_sinter_contract.py`.
