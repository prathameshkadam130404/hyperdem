# Architecture Decision Records (MADR 4.0.0)

| ID | Status | Title | Confirmation |
| :--- | :---: | :--- | :--- |
| [ADR-0001](0001-two-stream-tripartite-architecture.md) | `accepted` | Two-Stream $O(|E|)$ Bidirectional Tripartite GNN on Intact Correlated DEMs | `docs/specs/model-spec.md`, `tests/theorems/` |
| [ADR-0002](0002-dual-sinter-interface-and-dem-provenance.md) | `accepted` | Dual `sinter.Decoder` + `sinter.Sampler` Interface & Dual DEM SHA-256 Provenance | `tests/integration/test_sinter_contract.py`, `tests/unit/test_dem.py` |
| [ADR-0003](0003-pickle-free-artifacts-and-d-drive-uv-stack.md) | `accepted` | Pickle-Free `safetensors` Artifacts & Strict D-Drive `uv` / Windows Py3.13 Stack | `tests/unit/test_artifacts.py`, `tests/unit/test_governance_hooks.py` |
| [ADR-0004](0004-rejected-css-split-linear-spmm-delta-sparsity.md) | `rejected` | CSS Sector Splitting, Bare Linear $H_F=4$ SpMM, Neural Delta-Sparsity, $W=4$ Windows & Rust-PyO3 Split | Round-2 Red-Team Systems Audit |
| [ADR-0005](0005-rejected-theorem1-and-theorem2b-relay-dmem.md) | `rejected` | Theorem 1 Fisher Separation / $w_f$ Weighting, Theorem 2B, `Neural Relay-DMem`, and `AQ1/AQ2-RT` Framing | Round-2 Red-Team Math & Track-1 Audits |
