# `hyperdem` Documentation

Welcome to **`hyperdem`** — a pure-PyTorch, Windows-and-Linux native, DEM-native **Two-Stream Bidirectional Tripartite GNN `sinter.Decoder` & `sinter.Sampler`** for circuit-level qLDPC and hyperedge Quantum Error Correction.

## Core Design Highlights

- **Intact Correlated DEM Graph**: Parses `stim.DetectorErrorModel` directly into `(Detectors <-> Faults <-> Observables)` without splitting X/Z CSS sectors or requiring 2D grid coordinates.
- **Two-Stream $O(|E|)$ Architecture**: Combines Exact Extrinsic Neural Min-Sum (Stream A) with Asymmetric Node-Factorized Static-CSR SpMM & Bidirectional $V_L \leftrightarrow V_F$ message passing (Stream B).
- **Zero-Extension Portability**: Pure PyTorch 2.7+ (`cpu` and `cu128`) with pickle-free `safetensors` artifacts, canonical DEM SHA-256 provenance, and first-class `sinter` integration.

See [System Overview](architecture/system-overview.md) and [ADR Index](adr/INDEX.md) for architectural details.
