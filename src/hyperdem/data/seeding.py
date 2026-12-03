"""Deterministic multi-layer SeedSequence domain isolation."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class SeedBank:
    """Domain-separated deterministic seed generator using ``numpy.random.SeedSequence``."""

    master_seed: int

    def spawn_rng(self, domain: str, index: int = 0) -> np.random.Generator:
        """Spawn an isolated ``np.random.Generator`` for ``(domain, index)``."""
        domain_tag = sum((idx + 1) * ord(ch) for idx, ch in enumerate(domain))
        seq = np.random.SeedSequence([self.master_seed, domain_tag, index])
        return np.random.default_rng(seq)

    def spawn_int(self, domain: str, index: int = 0, upper: int = 2**31 - 1) -> int:
        """Spawn a deterministic integer seed for libraries like Stim."""
        rng = self.spawn_rng(domain, index=index)
        return int(rng.integers(0, upper))


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
