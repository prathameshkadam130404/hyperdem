---
name: training-resumption
description: >-
  Runbook for D-drive-isolated AMP BF16 streaming training, gradient checkpointing,
  and pickle-free atomic checkpoint resumption.
---

# Training & Resumption Runbook

1. Always source `. .\scripts\env.ps1` so caches, checkpoints, and `TEMP` stay on `D:\QMLA\`.
2. Use `torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)` WITHOUT `GradScaler`.
3. Use `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`.
4. Save model & EMA weights + Torch CPU/CUDA RNG state in `safetensors`, Python/NumPy RNG in `rng_meta.json`, and optimizer state loaded strictly with `weights_only=True`.
5. Write to `<dir>.tmp` and swap atomically with `os.replace`. Never exceed 4.5 GB VRAM on RTX 4050.
