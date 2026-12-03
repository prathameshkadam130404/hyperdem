---
name: sinter-benchmarking
description: >-
  Runbook for running Windows-spawn-safe sinter.collect benchmarks, confidence Pareto
  sweeps, and append-only results/ledger.jsonl logging with Wilson & Clopper-Pearson 95% CIs.
---

# Sinter Benchmarking Runbook

1. Keep `HyperDemDecoder` / `HyperDemSoftSampler` `__init__` strictly picklable primitives.
2. On CUDA (`num_workers=0` or `1`), use `start_batch_size=4096, max_batch_size=32768`. On multi-worker CPU, enforce `torch.set_num_threads(1)`.
3. Always evaluate matched baselines (`pymatching` correlated, `stimbposd`) on identical DEMs and shot budgets.
4. Report both Wilson and Clopper-Pearson 95% CIs and log every run (including negative/ablation runs) via `LedgerWriter.append()` to `results/ledger.jsonl`.
