---
status: accepted
date: 2026-12-03
decision-makers:
  - Prathamesh Kadam
---

# ADR-0001: Two-Stream $O(|E|)$ Bidirectional Tripartite GNN on Intact Correlated DEMs

## Context and Problem Statement

Symmetric edge-MLP tripartite DEM GNNs (`H=64`) consume ~41.4 GB training VRAM on circuit-level `BB72` (`M=432, N=4824, |E|=19296`), overflowing a 6 GB RTX 4050, while naive linear node-only CSR SpMM destroys check-node extrinsic parity and explaining-away. Furthermore, coordinate-free bipartite GNNs suffer an $\Omega(p^w)$ logical error floor on symmetric degenerate stabilizers.

## Decision Drivers

- Preserve exact check-node parity/min-sum reasoning and intact X-Z circuit-level correlations.
- Fit training comfortably inside `< 4.5 GB` VRAM on RTX 4050 (6 GB) with high GPU batch throughput.
- Guarantee expressivity separation against coordinate-free bipartite baselines via bidirectional $V_L \leftrightarrow V_F$.

## Considered Options

- Symmetric edge-MLP tripartite GNN (`H=64`) — OOM on 6 GB VRAM.
- Bare linear CSR SpMM (`H_F=4`) — loses extrinsic parity and explaining-away.
- **Two-Stream $O(|E|)$ Bidirectional Tripartite Block**: Stream A (Exact Extrinsic Neural Min-Sum, $H_{\text{bp}} \in [2, 4]$) + Stream B (Asymmetric Node-GNN $H_D=32, H_F=16, H_L=16$ via AMP-safe static-CSR SpMM + bidirectional $V_L \leftrightarrow V_F$).

## Decision Outcome

Chosen option: **Two-Stream $O(|E|)$ Bidirectional Tripartite Block** on the intact correlated `stim.DetectorErrorModel`.

### Consequences

- Eliminates $O(|E|H^2)$ edge-MLP allocations while retaining exact extrinsic check-node logic and X-Z correlations.
- Preserves PyTorch 2.7+ pure-Python portability on Windows + Python 3.13 (`torch.autograd` / `torch.library.custom_op`).

## Confirmation

Verified by `docs/specs/model-spec.md`, `tests/autograd/` (Phase 2), and `tests/theorems/` (Phase 2).
