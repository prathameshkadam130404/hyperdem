---
status: DRAFT
spec-version: "1.0"
last-updated: 2026-12-03
---

# Quantitative Go / No-Go Gates

All Phase-2 heavy RTX 4050 gates execute locally under the Local Execution Boundary and must pass before Phase 3 scaling.

| Gate ID | Target Benchmark | Mandatory Pass Criterion | Failure Action |
| :--- | :--- | :--- | :--- |
| **`M2-THM-0`** | Minimal weight-4 stabilizer DEM (`tests/theorems/`) | Coordinate-free Bipartite GNN produces identical embeddings on $s_A, s_B$ ($\Omega(p^2)$ floor); Bidirectional Tripartite separates at $T=2$ sequential rounds | Halt and fix `nn` bidirectional $V_L \leftrightarrow V_F$ wiring |
| **`M2-G1`** | Rotated Surface Code `d=3, r=3, p=0.005` & `d=5, r=5` (200k held-out shots) | Strictly beat correlated `PyMatching` by $\ge 10\%$ relative LER reduction | Tune Two-Stream capacities/supervision; do not advance to Phase 3 if unmet |
| **`M2-G2`** | Full correlated `BB72` (`[[72,12,6]]`, 6r, `p=0.003`, 50k held-out shots) | Match or beat `stimbposd` (`ms` + `osd_cs` order 5) on LER **AND** achieve $\ge 5\times$ higher batched throughput than symmetric `H=64` edge-MLP at **`< 4.5 GB` training VRAM** on RTX 4050 | Halt neural qLDPC claims and pivot scope before Phase 3 |
| **`M3-G1`** | Phase 3 Two-Stage Triage + `BB72`/`RSC` suite | Achieve 5×–15× throughput speedup over symmetric `H=64` edge-MLP (~5k–15k shots/s at $p=3\times 10^{-3}$) with intact LER & logged Pareto curves | Narrow triage thresholds or document negative result in `results/ledger.jsonl` |
