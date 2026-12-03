---
status: rejected
date: 2026-12-03
decision-makers:
  - Prathamesh Kadam
---

# ADR-0004: [REJECTED] CSS Sector Splitting, Bare Linear $H_F=4$ SpMM, Neural Delta-Sparsity, $W=4$ Windows & Rust-PyO3 Split

## Context and Problem Statement

Initial Phase-0 acceleration brainstorming proposed CSS X/Z DEM splitting, bare linear CSR SpMM (`H_F=4`), neural vacuum-subtracted delta-message sparsity, $W=4$ sliding windows for `BB144`, and a separate Rust-PyO3 INT8 AVX2 `batch=1` inference engine.

## Decision Outcome

**REJECTED** following context-isolated Red-Team Systems Prosecution:
1. **CSS Splitting + Y-Bridge**: Deletes X-Z ($Y$ and CNOT-hook) correlations that drive the 20–35% LER edge over `PyMatching`/`stimbposd`, and breaks DEM-agnosticism.
2. **Bare Linear CSR SpMM (`H_F=4`)**: Destroys check-node extrinsic parity and explaining-away on degree-45 `BB72` detectors.
3. **Neural Delta-Message Sparsity**: Fails on `BB72`'s $134\times$ 2-hop branching factor (>99% active edges by $t=2$) and yields 0× batched GPU speedup.
4. **$W=4$ Sliding Windows**: Violates $W \ge d$ fault tolerance on `BB144` ($d=12$) and `RSC d=7`.
5. **Rust-PyO3 INT8 AVX2 + `triton-windows` + cuSPARSE CUDA Graphs**: Misaligned with batched `sinter` (`B=1024+`), introduces severe Windows build/cuSPARSE capture fragility, and expands scope to 6 separate systems projects.

## Confirmation

Never re-introduce these mechanisms unless a new superseding ADR proves empirically in `results/ledger.jsonl` that the mathematical/systems obstructions are resolved.
