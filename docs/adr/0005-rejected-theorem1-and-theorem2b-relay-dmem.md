---
status: rejected
date: 2026-12-03
decision-makers:
  - Prathamesh Kadam
---

# ADR-0005: [REJECTED] Theorem 1 Fisher Separation / $w_f$ Weighting, Theorem 2B, `Neural Relay-DMem`, and `AQ1/AQ2-RT` Framing

## Context and Problem Statement

During discovery, three research/positioning concepts were evaluated and prosecuted by context-isolated Red-Team agents: (1) Theorem 1 (van Trees Fisher separation + $w_f$ coset-variance loss weighting), (2) Theorem 2B (1-WL even-orbit impossibility + `Neural Relay-DMem`), and (3) `open-alphaqubit` (`AQ1`/`AQ2-RT` surface/color transformer framing).

## Decision Outcome

**REJECTED** following context-isolated Red-Team Prosecution:
1. **Theorem 1 & $w_f$ Weighting**: Conflates channel-parameter estimation $\eta_f$ with decoder learning; drops $N\mathbf{I}_s(\eta)$ in conditional van Trees; relies on a vacuous $\binom{n}{\lceil d/2\rceil} p_{\max}^{\lceil d/2\rceil}$ bound ($8.93\times 10^4$ on `BB144`); $w_f$ is `#P`-complete / zero-collision / $\approx 0.998$-constant; joint fault+logical BCE + log-uniform multi-$p$ is already published in `POLYMECHANON` (`arXiv:2610.01683`).
2. **Theorem 2B & `Neural Relay-DMem`**: Odd-$d$ rotated surface codes have zero even-orbit fixed checks; circuit-level `BB72` 7-layer CNOT schedules break 75% of bulk mechanisms with 5× $p_R/p_L$ asymmetry; degenerate pairs share the same logical coset; `Neural Relay-DMem` adds a 4–8× latency tax for a non-problem.
3. **`AQ1`/`AQ2-RT` & `open-alphaqubit` Branding**: 50M–2.5B TPU shot budgets cannot fit a 6 GB RTX 4050; `sinter.Decoder` strips soft I/Q readout; `NVIDIA/Ising-Decoding` owns open surface/color weights; Google trademark liability.

## Confirmation

Retain only the surviving Coordinate-Free Bipartite vs. Bidirectional Tripartite Separation Theorem (`docs/specs/theorem-spec.md`) and credit `POLYMECHANON` / `Neural Triage` / Orchard–Woodbury / Sivak et al. accurately.
