# System Architecture Overview

## 1. Acyclic Internal Package DAG

`src/hyperdem/` enforces a strict one-way import hierarchy checked in CI by `scripts/verify_imports_dag.py`:

```text
exceptions, config
   └──► dem
         ├──► data
         └──► nn (primitives ──► layers ──► models)   [ZERO imports from training / sinter / cli]
               └──► artifacts
                     ├──► training
                     └──► inference ──► sinter
                           └──► evaluation
                                 └──► cli
```

## 2. Two-Stream Bidirectional Tripartite Architecture (Phase 2 Target)

1. **Canonical DEM Compilation (`hyperdem.dem`)**: Flattens `stim.DetectorErrorModel`, merges identical `(detectors, observables)` fault mechanisms via independent XOR probability combination, optionally absorbs exact $L_k = \emptyset$ degree-1 boundary faults into detector self-bias, and emits intact correlated tripartite CSR/COO incidence structures plus dual SHA-256 digests (`dem_topology_sha256`, `dem_exact_sha256`).
2. **Stream A — Exact Extrinsic Neural Min-Sum**: Single $O(|E|)$ pass over detectors computing `(total_sign, min1, argmin1, min2)` so every incident fault recovers its exact extrinsic parity sign-product and minimum in $O(1)$ without edge-MLP overhead.
3. **Stream B — Asymmetric Node-GNN ($H_D=32, H_F=16, H_L=16$) + Bidirectional $V_L \leftrightarrow V_F$**: Node-major static-CSR SpMM (`A_df @ X_f`, `A_fd @ X_d`) wrapped in an AMP-safe custom op returning `None` for `grad_A`, paired with bidirectional observable-fault coupling required by the Coordinate-Free Separation Theorem.
4. **Sinter Execution & Triage (`hyperdem.sinter`)**: CPU packed-`uint8` zero-syndrome short-circuit, Windows `spawn`-picklable `HyperDemDecoder(sinter.Decoder)`, and `HyperDemSoftSampler(sinter.Sampler)` for confidence-gated post-selection Pareto curves.
