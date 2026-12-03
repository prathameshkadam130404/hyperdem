---
name: autograd-kernels
description: >-
  Runbook for implementing and verifying custom PyTorch 2.6+ static-CSR SpMM and exact
  extrinsic Min-Sum operators under FP64 gradcheck, opcheck, and BF16/FP16 autocast.
---

# Autograd Kernels Runbook

1. Register ops with `@torch.library.custom_op` + `register_fake` + `register_autograd` (or AMP-safe `@torch.amp.custom_fwd(device_type=...)` returning `None` for `grad_A` so FP16/BF16 skips `sampled_addmm`).
2. Keep internal reductions and log-sum-exp / min-sum accumulations in FP32 when needed for stability.
3. Verify every primitive in `tests/autograd/`:
   - `torch.autograd.gradcheck` in FP64 (`eps=1e-6`)
   - `torch.library.opcheck`
   - `torch.compile(fn, fullgraph=True)`
   - Dense FP64 reference parity across FP32, BF16, and FP16.
