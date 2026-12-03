---
status: DRAFT
spec-version: "1.0"
last-updated: 2026-12-03
---

# Model Specification: Two-Stream $O(|E|)$ Bidirectional Tripartite GNN

## 1. Input Representation (`CompiledDEM`)

- Intact correlated `stim.DetectorErrorModel` (zero CSS X/Z splitting).
- Three node partitions: Detectors ($V_D$, size $M$), Error Mechanisms ($V_F$, size $N$), Logical Observables ($V_L$, size $K$).
- Coordinate-free intrinsic node features by default (normalized degrees, prior log-odds LLR $\lambda_f = \log\frac{p_f}{1-p_f}$, relative LLR, logical-connectivity indicator, absorbed trivial degree-1 bias). Optional `(x, y, t)` coordinates gated by `include_coords=True`.

## 2. Two-Stream Recurrent Core ($T$ Macro-Iterations)

1. **Stream A — Exact Extrinsic Neural Min-Sum ($H_{\text{bp}} \in [2, 4]$)**:
   - Detector-to-fault pass computes `(total_sign, min1, argmin1, min2)` per detector $c$ in one $O(|E|)$ pass.
   - Each incident fault $v$ recovers its exact extrinsic parity sign-product and minimum in $O(1)$, modulated by learnable per-iteration/degree damping and scaling.
2. **Stream B — Asymmetric Node-GNN ($H_D=32, H_F=16, H_L=16$) + Bidirectional $V_L \leftrightarrow V_F$**:
   - Node-major static-CSR SpMM (`A_df @ X_f`, `A_fd @ X_d`) wrapped in an AMP-safe custom op returning `None` for `grad_A` (avoiding `sampled_addmm` FP16/BF16 crash).
   - Bidirectional $V_L \leftrightarrow V_F$ message exchange feeding logical context back into fault updates (per `theorem-spec.md`).
3. **Training Supervision & Precision**:
   - Joint fault + logical BCE with quadratic iteration weights $w_t \propto t^2$ (`POLYMECHANON`, `arXiv:2610.01683`) under log-uniform multi-$p$ streaming Stim sampling (`return_errors=True`).
   - AMP BF16 without `GradScaler`; FP32 master weights & losses; `checkpoint(..., use_reentrant=False)`.
