---
name: dem-compiler
description: >-
  Runbook for compiling Stim DetectorErrorModels into canonical correlated tripartite graphs
  with dual SHA-256 provenance and lossless L_k=empty degree-1 absorption.
---

# DEM Compiler Runbook

1. Flatten via `dem.flattened()` before extracting detector/observable targets or coordinates.
2. Never split X and Z CSS sectors (see rejected ADR-0004). Keep the intact correlated DEM.
3. Combine duplicate `(detectors, observables)` targets via exact independent XOR: `p12 = p1*(1-p2) + p2*(1-p1)`.
4. Only absorb degree-1 faults whose observable mask is empty (`len(obs) == 0`).
5. Compute both `dem_topology_sha256` (probability-agnostic) and `dem_exact_sha256`.
