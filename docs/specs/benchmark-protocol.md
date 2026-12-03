---
status: DRAFT
spec-version: "1.0"
last-updated: 2026-12-03
---

# Benchmark Protocol

## 1. Standard Circuits & Noise Models

1. **Rotated Surface Codes** (`stim.Circuit.generated("surface_code:rotated_memory_z", ...)`): `d in {3, 5, 7}`, `rounds = d`, circuit-level depolarizing noise `p in [0.001, 0.006]`.
2. **Bivariate Bicycle qLDPC (`BB72`, `[[72, 12, 6]]`)**: 6-round Bravyi et al. 7-layer CNOT circuit-level noise (`p in [0.001, 0.005]`).
3. **LaCross qLDPC (`[[34,4,3]]` / `[[100,4,5]]`)**: weight-6 stabilizers under circuit-level noise.
4. **Hardware Sanity Evaluation (Phase 3, eval-only)**: Google Willow color code Zenodo archive (`10.5281/zenodo.14238944`, `738.5 MB`, `CC-BY-4.0`), stored strictly under `D:\QMLA\`.

## 2. Matched Baselines

- **Correlated MWPM**: `pymatching.Matching.from_detector_error_model(dem.detector_error_model(decompose_errors=True))` (for surface codes).
- **qLDPC Classical Reference**: `stimbposd` (`bp_method="ms"`, `osd_method="osd_cs"`, `osd_order=5`).
- **Naive Neural Reference (Throughput/VRAM Ablation)**: Symmetric `H=64` edge-MLP tripartite GNN.

## 3. Statistical Reporting Rules

- Every LER measurement MUST report `shots`, `errors`, `ler`, **95% Wilson CI**, and **95% exact Clopper-Pearson CI** (`scipy.stats.binomtest`).
- Every executed run (including negative and crashed runs) MUST be appended to `results/ledger.jsonl`.
