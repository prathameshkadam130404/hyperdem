---
status: DRAFT
spec-version: "1.0"
last-updated: 2026-12-03
---

# Theorem Specification & Verification Traceability

## Theorem 1 (Coordinate-Free Bipartite vs. Bidirectional Tripartite Logical Expressivity Separation)

Let $G_{\text{bip}} = (V_D, V_F, E_{DF}, \mathbf{p})$ be a coordinate-free DEM Tanner graph containing a weight-$2w$ stabilizer $g \in \ker(H) \cap \ker(L)$ and two complementary weight-$w$ partitions $A_1 \sqcup A_2 = B_1 \sqcup B_2 = \operatorname{supp}(g)$ with $L_j(A_1) \neq L_j(B_1)$ and unique minimum-weight syndromes $s_A, s_B$. Suppose there exists a bipartite automorphism $\tau \in \operatorname{Aut}(G_{\text{bip}})$ (globally on periodic/symmetric codes, or locally on the $T$-hop ball around $\operatorname{supp}(g)$ in the bulk of a distance-$d$ surface code for $T < \lfloor d/2 \rfloor$) satisfying $\tau(s_A) = s_B$ and $\tau(\operatorname{supp}(g)) = \operatorname{supp}(g)$ while $\tau$ does **not** preserve $L_j$. Then:

1. **Bipartite Obstruction**: For **every** deterministic permutation-equivariant Bipartite MPNN ($V_D \leftrightarrow V_F$ only, arbitrary hidden width and depth $T$) and **every** readout head $\Phi(\{h_f^{(T)}\}_{f \in L_j})$ (MLP, DeepSets, attention, or parity), the fault-embedding multisets on $s_A$ and $s_B$ are identical, forcing an $\Omega(p^w)$ logical error floor without external $O(n^3)$ algebraic fallback.
2. **Bidirectional Tripartite Separation in $T = 2$ Sequential Rounds**: Augmenting $G_{\text{bip}}$ with logical nodes $V_L$ and **bidirectional $V_L \leftrightarrow V_F$** message passing breaks $\tau$ via the exact 4-hop path $V_L \to V_F \to V_D \to V_F \to V_L$, separating $s_A$ and $s_B$ with $\Theta(1)$ margin in $T = 2$ sequential rounds ($4$ synchronous layers), independent of $d$.

*Scope Disclosure*: Strictly applies to coordinate-free DEM architectures (needed for zero-shot distance/code extrapolation).

## Traceability Matrix

| Theorem ID | Statement Summary | Automated Test Target | Phase Target |
| :--- | :--- | :--- | :---: |
| `THM-CF-SEP-01` | Coordinate-free Bipartite GNN fails on symmetric stabilizer DEM ($s_A$ vs $s_B$); Bidirectional Tripartite separates in $T=2$ sequential rounds | `tests/theorems/test_coordinate_free_separation.py` | Phase 2 |
