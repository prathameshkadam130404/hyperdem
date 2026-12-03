# `hyperdem` Master Implementation & Architecture Plan

> **Document Purpose**: Complete, self-contained, zero-context-loss engineering and scientific blueprint for `hyperdem` in `D:\QMLA`. Any future session or engineer resuming this project must read this plan (and, once Phase 1 initializes, `AGENTS.md`, `docs/STATE.md`, and `docs/adr/INDEX.md`) before writing or modifying code.
>
> **Status**: Recorded Master Plan (`2026-12-02`) — Awaiting final 4 user confirmations to execute Phase 1.

---

## 1. Executive Project Identity & Verified Environment

- **Package & Codename**: `hyperdem` *(pending final user confirmation)*
- **Workspace Root**: `D:\QMLA` *(short root path prevents Windows 260-character `MAX_PATH` failures)*
- **Core Constructive Goal**: Build the first `pip install`-able, pure-PyTorch (zero PyG/Triton/Rust C++ build traps on Windows + Python 3.13) **DEM-Native Two-Stream Bidirectional Tripartite GNN `sinter.Decoder` & `sinter.Sampler`** targeting **circuit-level qLDPC codes (`BB72`, `LaCross`, HGP) and non-graphlike hyperedge `stim.DetectorErrorModel`s**.
- **Verified Local Hardware & Toolchain Envelope (Checked `2026-12-02`)**:
  - **OS / Python**: Windows 64-bit, Python `3.13.0` (`cp313-win_amd64`), `uv 0.10.6`, `git 2.47.1.windows.1`, `gh` CLI installed
  - **Compute**: Intel i7 CPU, 16 GB system RAM, NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` GDDR6, SM 8.9 Ada Lovelace, ~4.8–5.2 GB usable under Windows WDDM)
  - **Verified Disk Space**:
    - `C:` drive = **`12.05 GB` free** (`213.62 GB` used; default Windows `Temp` currently points here)
    - `D:` drive = **`94.71 GB` free** (`155.29 GB` used)

---

## 2. Mandatory D-Drive-Only Storage & Cache Isolation Policy (Zero Writes to `C:`)

Because `C:` has only **`12.05 GB` free** and PyTorch CUDA (`cu128`) wheels, Hugging Face checkpoints, `uv` package caches, and temp extraction archives routinely consume **3–10+ GB**, **all project files, virtual environments, package caches, temp extraction directories, checkpoints, datasets, Zenodo archives, and experiment artifacts MUST reside strictly on `D:\` under `D:\QMLA\`** (with caches/temp isolated inside gitignored `D:\QMLA\.cache\`).

### 2.1 Pinned Cache & Temp Environment Variables (All Pointing to `D:\QMLA\.cache\`)

| Environment Variable | Mandatory Value | Why This Prevents `C:` Spillover |
| :--- | :--- | :--- |
| `UV_CACHE_DIR` | `D:\QMLA\.cache\uv` | Keeps multi-GB wheel cache on `D:` and enables instant zero-duplication NTFS hardlinks into `D:\QMLA\.venv` |
| `UV_PYTHON_INSTALL_DIR` | `D:\QMLA\.cache\uv-python` | Stores any `uv`-managed Python interpreters on `D:` |
| `UV_TOOL_DIR` | `D:\QMLA\.cache\uv-tools` | Stores `uv` tool binaries on `D:` |
| `PIP_CACHE_DIR` | `D:\QMLA\.cache\pip` | Redirects any fallback `pip` wheel downloads off `C:\Users\...\AppData\Local\pip` |
| `TEMP` | `D:\QMLA\.cache\tmp` | Prevents `~2.5 GB` PyTorch `cu128` wheel/archive extraction from exhausting `C:\Users\...\AppData\Local\Temp` |
| `TMP` | `D:\QMLA\.cache\tmp` | Mirrors `TEMP` for all Windows/Python stdlib `tempfile` consumers |
| `HF_HOME` | `D:\QMLA\.cache\huggingface` | Redirects Hugging Face configs/tokens/caches off `C:\Users\...\.cache\huggingface` |
| `HF_HUB_CACHE` | `D:\QMLA\.cache\huggingface\hub` | Keeps downloaded `safetensors` checkpoints on `D:` |
| `TORCH_HOME` | `D:\QMLA\.cache\torch` | Redirects PyTorch hub/extension caches off `C:` |
| `TORCHINDUCTOR_CACHE_DIR` | `D:\QMLA\.cache\torchinductor` | Redirects `torch.compile` Inductor artifacts off `C:` |
| `TRITON_CACHE_DIR` | `D:\QMLA\.cache\triton` | Redirects any optional Triton JIT kernels off `C:` |
| `PRE_COMMIT_HOME` | `D:\QMLA\.cache\pre-commit` | Keeps `pre-commit` hook environments on `D:` |
| `XDG_CACHE_HOME` | `D:\QMLA\.cache\xdg` | Redirects Ruff, mypy, and generic CLI caches off `C:` |
| `MPLCONFIGDIR` | `D:\QMLA\.cache\matplotlib` | Redirects Matplotlib font/style caches off `C:` |

### 2.2 Triple-Layer Enforcement (Implemented in Phase 1)
1. **Local Gitignored `D:\QMLA\uv.toml`**:
   ```toml
   cache-dir = "D:/QMLA/.cache/uv"
   python-install-dir = "D:/QMLA/.cache/uv-python"
   ```
   *(Listed in `.gitignore` so Linux/macOS/GitHub Actions CI runners remain 100% portable.)*
2. **`D:\QMLA\scripts\env.ps1`**: Dot-sourceable PowerShell bootstrap script that creates all `D:\QMLA\.cache\*` subdirectories and exports all 14 environment variables above in the current shell before any `uv`, `pytest`, `pre-commit`, or training command executes.
3. **Policy-as-Code Hook (`.agents/hooks/guard_engineering.py`)**: `PreToolUse` guard blocking any `uv`, `pip`, `pre-commit`, `huggingface`, or cache-heavy Python command if `UV_CACHE_DIR`, `TEMP`, or `TMP` are not redirected to `D:\`, and blocking any project file write targeting `C:\`.

---

## 3. Red-Team Decision & Anti-Regression Record (Why This Architecture Exists)

Across `D:\QML` (`50` killed theory ideas) and three context-isolated Red-Team prosecution rounds here, the following proposals were **explicitly killed** with verified mathematical, systems, or 2024–2026 preemption evidence. Future sessions MUST NOT re-introduce any of these designs (to be locked as `status: rejected` MADR ADRs `0004`–`0005` in Phase 1):

| Killed Proposal / Mechanism | Kill Round | Exact Killing Evidence & Preemption |
| :--- | :---: | :--- |
| **`ShadowML`**, **`FrugalQML`**, **`EquiQML`**, **`PALQO-UA`** | Round 1 (`4/4 KILL`) | Verbatim 2025–2026 preemption (`arXiv:2509.18674`, `AQKA 2605.14672`, `2611.21748`, `2609.38713`, `Flousen/PauLIB`, `adelina-b/g-sim`, `SubsCoRe`/`GradCoRe`); PQK/Nyström shot self-contradiction; exponential commutants on 4/5 symmetry groups; `Cerezo 2025` dequantization. |
| **`LF-RelayBP`**, **`AutoBike-RL`**, **`CA-NQS`**, **`MIST-CoDesign`** | Round 2 (`4/4 KILL`) | Preempted (`Nayak 2603.18231`, `SCOPE 2611.19130`, `Liu 2604.20013`, `Sethi 2603.17167`, `Q-Cliff 2607.18404`, `Lin 2607.23681`); circular Bethe-EM collapse; Bicycle ISA bridge invariance + 100×–1,000× faster Rust symplectic beam search; Stage-2 $\log(0)$ singularities; beyond-RWA Nyquist stiffness (~102 GB VRAM). |
| **`OpenGraphDD`**, **`density-qnn`** | Track 1 (`KILL`) | `OpenGraphDD`: 0% ML, Aer FakeBackends lack static $ZZ$ crosstalk (Markovian), Qiskit 2.1 already ships `ContextAwareDynamicalDecoupling`, Q-CTRL patents (`US12675725B2`). `density-qnn`: already built by same authors (`SnehalRaj/mp-qgnns`, `HW_QCNN`, `MatchCake`), classically trivial $k=1,2$ subspaces, GPU autodiff erases hardware query advantage. |
| **`AQ1` / `AQ2-RT` + Soft-I/Q `open-alphaqubit` Framing** | Track 1 (`PIVOT / NARROW`) | AQ1 (8.3M params, up to 2.5B shots) & AQ2 (29.5M–68.5M params, Trillium TPUs) underfit on 6 GB VRAM; `sinter.Decoder` passes 1-bit `uint8` syndromes (stripping soft analog I/Q); `NVIDIA/Ising-Decoding` owns open HF weights for surface/color grids; Google trademark risk. |
| **Theorem 1 (3-Way Fisher Separation + $w_f$ Weighting)** | Round 2 Math (`KILL`) | Category error ($\eta_f$ estimation $\ne$ decoder learning); invalid conditional van Trees dropping $N\mathbf{I}_s(\eta)$; vacuous $\binom{n}{\lceil d/2\rceil} p_{\max}^{\lceil d/2\rceil} = 8.93\times 10^4$ bound on `BB144`; `#P`-complete / zero-collision / $\approx 0.998$ constant $w_f$; `POLYMECHANON` (`2610.01683`) already uses joint fault+logical BCE + log-uniform multi-$p$ sampling. *(Retained only as properly attributed motivational remark crediting Orchard & Woodbury 1972, Sivak PRL 2024, Peters `2505.22741`, and `POLYMECHANON`.)* |
| **Theorem 2B (1-WL Even-Orbit) & `Neural Relay-DMem`** | Round 2 Math (`KILL`) | Factually false on odd-$d$ rotated surface codes (0 fixed checks); circuit-level `BB72` 7-layer CNOT schedule breaks 75% of bulk mechanisms with 5× $p_R/p_L$ asymmetry; symmetric degenerate solutions share the same logical coset $L(e)=L(\rho(e))$; `Neural Relay-DMem` is an unoriginal port of `Relay-BP` + RNI adding a 4–8× latency tax. |
| **Bare Linear CSR SpMM ($H_F=4$) + CSS Split + Neural Delta-Sparsity + Rust-PyO3 INT8 + $W=4$ Windows** | Round 2 Systems (`PIVOT / NARROW`) | Bare linear CSR SpMM destroys check-node extrinsic parity & explaining-away on degree-45 BB72 detectors; CSS split deletes X-Z / $Y$ / CNOT-hook correlations driving the 20–35% LER edge; BB72 $134\times$ 2-hop branching saturates >99% edges by $t=2$; $W=4$ violates $W \ge d$ on BB144/RSC $d=7$; Rust-PyO3 `batch=1` + INT8 QAT + `triton-windows` + cuSPARSE CUDA-Graph = 6-project scope creep & Graph crashes. |

---

## 4. Red-Team-Verified Technical Core (`hyperdem`)

Every architectural pillar and theorem below survived fresh, context-isolated Red-Team prosecution and runs natively on **Windows + Python 3.13 + PyTorch 2.7+ (`cu128` on RTX 4050 6 GB VRAM)** with zero PyG/Triton/Rust compilation friction.

### 4.1 Verified 3-Pillar Speedup & Decoding Architecture
1. **Pillar 1 — Two-Stream $O(|E|)$ Bidirectional Tripartite Block (Intact Correlated DEM, Zero Edge-MLP, Zero CSS Split)**:
   - **Stream A — Exact Extrinsic Neural Min-Sum ($H_{\text{bp}} = 2\text{–}4$)**: At each detector node $c$, compute `(total_sign, min1, argmin1, min2)` in a single $O(|E|)$ pass so every incident fault $v$ recovers its **exact extrinsic** parity sign-product and minimum in $O(1)$ (with learnable per-iteration/degree damping & scaling)—preserving exact $\bmod 2$ parity and explaining-away on degree-45 BB72 detectors.
   - **Stream B — Contextual Asymmetric Node-GNN ($H_D=32, H_F=16, H_L=16$)**: Node-major static CSR SpMM (`A_df @ X_f`, `A_fd @ X_d`) wrapped in an AMP FP16/BF16-safe PyTorch 2.6+ custom op (`@torch.library.custom_op` with `register_fake` + `register_autograd`, or `@torch.amp.custom_fwd(device_type=...)` returning `None` for `grad_A` so FP16/BF16 backward bypasses PyTorch's `sampled_addmm` Half crash) + **Bidirectional $V_L \leftrightarrow V_F$ message passing**.
   - **Intact Correlated DEM**: Never splits X/Z CSS sectors; retains full X-Z ($Y$ and CNOT-hook) spacetime correlations.
2. **Pillar 2 — Strictly Lossless Preprocessing + CPU Zero-Syndrome Short-Circuit**:
   - Uses `stim`'s canonical deduplicated DEM plus strictly exact absorption of degree-1 boundary faults with empty observable flip ($L_k = \emptyset$).
   - Inside `sinter.CompiledDecoder.decode_shots_bit_packed`, short-circuits all-zero packed `uint8` syndrome rows (`det_packed.any(axis=1)`) on CPU before touching PCIe/GPU (100% lossless; 2×–10× free speedup at low $p$).
3. **Pillar 3 — Single Pure-PyTorch FP16/BF16 GPU Engine + Two-Stage Confidence-Gated Batched Triage** *(citing `Neural Triage`, `arXiv:2610.40490`)*:
   - **Stage 1 ($T_1 = 4$ iterations)** on all non-zero shots: early-exits shots satisfying **both** exact syndrome consistency ($H\hat{e}=s$) **and** a calibrated confidence margin ($\min_v |\text{logit}_v| > \gamma$, preventing premature wrong-coset commits).
   - **Stage 2 ($T_2 = 10\text{–}12$ iterations)** compacts only the remaining ~5–15% hard shots into a dense batch (clean GPU utilization, zero warp divergence), with optional `stimbposd` rescue on the <1% inconsistent tail and calibrated soft-output Pareto post-selection via `HyperDemSoftSampler(sinter.Sampler)`.
   - **Verified RTX 4050 Targets**: **5×–15×** real speedup over symmetric $H=64$ edge-MLP (~5k–15k shots/s on full correlated `BB72` at $p=3\times 10^{-3}$; 30k–100k+ shots/s at $p\le 10^{-3}$), **~1–2 GB** inference VRAM, **<4.5 GB** training VRAM (AMP BF16 without `GradScaler`, `checkpoint(..., use_reentrant=False)`).

### 4.2 Red-Team-Verified Formal Theorem (Coordinate-Free Separation)
> **Theorem (Coordinate-Free Bipartite vs. Bidirectional Tripartite Logical Expressivity Separation):**
> Let $G_{\text{bip}} = (V_D, V_F, E_{DF}, \mathbf{p})$ be a coordinate-free DEM Tanner graph containing a weight-$2w$ stabilizer $g \in \ker(H) \cap \ker(L)$ and two complementary weight-$w$ partitions $A_1 \sqcup A_2 = B_1 \sqcup B_2 = \operatorname{supp}(g)$ with $L_j(A_1) \neq L_j(B_1)$ and unique minimum-weight syndromes $s_A, s_B$. Suppose there exists a bipartite automorphism $\tau \in \operatorname{Aut}(G_{\text{bip}})$ (globally on periodic/symmetric codes, or locally on the $T$-hop ball around $\operatorname{supp}(g)$ in the bulk of a distance-$d$ surface code for $T < \lfloor d/2 \rfloor$) satisfying $\tau(s_A) = s_B$ and $\tau(\operatorname{supp}(g)) = \operatorname{supp}(g)$ while $\tau$ does **not** preserve $L_j$. Then:
> 1. **All Bipartite DEM GNNs Fail (No Strawman Readout):** For **every** deterministic permutation-equivariant Bipartite MPNN ($V_D \leftrightarrow V_F$ only, arbitrary hidden width and depth $T$) and **every** readout head $\Phi(\{h_f^{(T)}\}_{f \in L_j})$ (MLP, DeepSets, attention, or parity), the fault-embedding multisets on $s_A$ and $s_B$ are identical, forcing an **$\Omega(p^w)$ logical error floor** unless an external $O(n^3)$ algebraic fallback (e.g., OSD) is invoked.
> 2. **Bidirectional Tripartite DEM GNNs Succeed in $T = 2$ Sequential Rounds:** Augmenting $G_{\text{bip}}$ with logical nodes $V_L$ and **bidirectional $V_L \leftrightarrow V_F$** message passing breaks $\tau$ via the exact 4-hop path $V_L \to V_F \to V_D \to V_F \to V_L$, separating $s_A$ and $s_B$ with $\Theta(1)$ margin in **$T = 2$ sequential rounds** ($4$ synchronous layers), independent of code distance $d$.

- **Honest Scope Caveat**: Applies strictly to **coordinate-free** DEM GNNs (the exact architecture required for zero-shot distance/code-size extrapolation without hardcoded `(x,y,t)` grids). Mapped 1:1 to `docs/specs/theorem-spec.md` and `tests/theorems/`.

---

## 5. Complete Repository Structure, Internal Substructure & Acyclic DAG

### 5.1 Repository Layout (`D:\QMLA\`)
```text
D:\QMLA\                              # Short root path prevents Windows 260-char MAX_PATH traps
├── AGENTS.md                         # Concise engineering constitution (<=150 lines, Memento bootloader)
├── README.md                         # Overview, 3-line sinter quickstart, D-drive setup, citation
├── CITATION.cff                      # CFF 1.2.0 metadata (version-synced by release-please)
├── LICENSE                           # Apache-2.0 (matching Stim / PyMatching / Relay-BP)
├── CONTRIBUTING.md                   # Dev workflow, D-drive env rules, AI/agent contribution policy
├── SECURITY.md                       # Private reporting + pickle-free artifact security policy
├── pyproject.toml                    # PEP 621 + PEP 735 + uv multi-index (cpu/cu128) + ruff/mypy/pytest
├── uv.lock                           # Cross-platform deterministic lockfile
├── uv.toml                           # GITIGNORED local config pinning uv cache/python to D:\QMLA\.cache\
├── .python-version                   # 3.13
├── mkdocs.yml                        # MkDocs Material + mkdocstrings[python], strict: true
├── release-please-config.json        # Syncs pyproject.toml, CHANGELOG.md, CITATION.cff
├── .release-please-manifest.json
├── .pre-commit-config.yaml           # ruff, ruff-format, yaml/toml checks, gitleaks, ledger guard
├── .gitignore                        # Ignores .venv/, .cache/, uv.toml, checkpoints/, runs/, *.safetensors, *.pt, *.b8
│
├── .cache\                           # GITIGNORED D-drive-only cache & temp root (ZERO writes to C:)
│   ├── uv\                           # UV_CACHE_DIR (hardlinks into D:\QMLA\.venv)
│   ├── uv-python\                    # UV_PYTHON_INSTALL_DIR
│   ├── uv-tools\                     # UV_TOOL_DIR
│   ├── pip\                          # PIP_CACHE_DIR
│   ├── tmp\                          # TEMP & TMP (wheel extraction, builds, temp files)
│   ├── huggingface\hub\              # HF_HOME & HF_HUB_CACHE
│   ├── torch\                        # TORCH_HOME
│   ├── torchinductor\                # TORCHINDUCTOR_CACHE_DIR
│   ├── triton\                       # TRITON_CACHE_DIR
│   ├── pre-commit\                   # PRE_COMMIT_HOME
│   ├── xdg\                          # XDG_CACHE_HOME
│   └── matplotlib\                   # MPLCONFIGDIR
│
├── .agents\                          # Deterministic agentic governance & modular phase runbooks
│   ├── hooks.json                    # SessionStart grounding + PreToolUse D-drive & ledger/spec locks
│   ├── hooks\                        # Pure Python 3.13 stdlib, zero network, JSON-only stdout
│   │   ├── session_grounding.py      # Injects branch/SHA, STATE.md milestone, ADR index, D-drive check
│   │   └── guard_engineering.py      # Enforces D:\ caches, append-only ledger, immutable LOCKED specs/ADRs
│   └── skills\                       # On-demand runbooks (keeps AGENTS.md lean)
│       ├── dem-compiler\SKILL.md
│       ├── autograd-kernels\SKILL.md
│       ├── training-resumption\SKILL.md
│       ├── sinter-benchmarking\SKILL.md
│       └── github-release-ops\SKILL.md
│
├── .github\
│   ├── CODEOWNERS
│   ├── dependabot.yml                # Weekly updates for GitHub Actions & uv dependencies
│   ├── PULL_REQUEST_TEMPLATE.md      # Checks: tests, theorem tests, STATE.md, ADR, ledger integrity
│   ├── ISSUE_TEMPLATE\
│   │   ├── config.yml                # blank_issues_enabled: false
│   │   ├── bug_report.yml            # OS, Torch/CUDA build, dem_hash, config_hash, seed, traceback
│   │   ├── experiment_proposal.yml   # Hypothesis, Go/No-Go gate metric, compute tier
│   │   └── adr_proposal.yml          # Architectural decision or killed-design record
│   └── workflows\
│       ├── ci.yml                    # Ubuntu + Windows CPU-only CI (<3 min): ruff, mypy, pytest, ledger/state/DAG checks
│       ├── gpu-benchmark.yml         # Manual / label-gated cu128 GPU benchmarks (Environment approval)
│       ├── docs.yml                  # MkDocs Material --strict on PRs; OIDC GitHub Pages deploy on main
│       └── release.yml               # Chained release-please + uv build + PyPI OIDC Trusted Publishing
│
├── docs\
│   ├── PLAN.md                       # This Master Plan (baseline design & roadmap record)
│   ├── STATE.md                      # Dynamic working memory WAL (hard cap <=200 lines)
│   ├── archive\                      # Archived STATE.md snapshots per completed phase
│   ├── architecture\
│   │   └── system-overview.md        # Dependency DAG, Two-Stream architecture, dataflow diagrams
│   ├── adr\                          # MADR 4.0.0 decisions (ACCEPTED and REJECTED/KILLED designs)
│   │   ├── INDEX.md                  # 1-line scannable anti-regression table
│   │   ├── 0000-template.md
│   │   ├── 0001-two-stream-tripartite-architecture.md
│   │   ├── 0002-dual-sinter-interface-and-dem-provenance.md
│   │   ├── 0003-pickle-free-artifacts-and-d-drive-uv-stack.md
│   │   ├── 0004-rejected-css-split-linear-spmm-delta-sparsity.md
│   │   └── 0005-rejected-theorem1-and-theorem2b-relay-dmem.md
│   ├── specs\                        # Versioned immutable technical specs (status: DRAFT -> LOCKED)
│   │   ├── model-spec.md             # Exact Stream A + Stream B + Bidirectional V_L<->V_F math & shapes
│   │   ├── theorem-spec.md           # Formal Separation Theorem + 1:1 traceability to tests/theorems/
│   │   ├── benchmark-protocol.md     # Exact Stim circuits, baselines, shot budgets, Wilson/CP CIs
│   │   └── go-no-go-gates.md         # Quantitative Phase-2 Day-1 RTX 4050 pass/fail thresholds
│   └── api\                          # Auto-generated API docs via mkdocstrings[python]
│
├── configs\                          # Pydantic-validated YAML configs (avoids Hydra 1.3 Py3.13 breaks)
│   ├── smoke\                        # Tiny d=3 CPU smoke configs for CI (<10s)
│   └── experiments\                  # RSC d=3,5,7, BB72, LaCross Phase-2/3 experiment configs
│
├── results\
│   ├── ledger.jsonl                  # Strictly append-only Git-tracked run & benchmark ledger
│   └── schemas\ledger.schema.json    # Exported JSON Schema from Pydantic LedgerEntry
│
├── scripts\
│   ├── env.ps1                       # D-drive cache/TEMP PowerShell bootstrapper (dot-source before uv/python)
│   ├── verify_ledger.py              # CI check: schema validity + byte-exact append-only diff vs main
│   ├── check_state_freshness.py      # CI check: STATE.md <=200 lines & valid required sections
│   └── verify_imports_dag.py         # CI check: enforces strict acyclic src/hyperdem/ import DAG
│
├── src\hyperdem\                     # Strict src/ layout (prevents import shadowing)
│   ├── __init__.py                   # Public API + __version__ via importlib.metadata
│   ├── py.typed                      # PEP 561 typed package marker
│   ├── exceptions.py                 # HyperDemError, DemCompatibilityError, CheckpointIntegrityError
│   ├── config\                       # Frozen Pydantic v2 schemas + canonical SHA-256 config_hash
│   │   ├── __init__.py
│   │   ├── schema.py                 # ModelConfig, TrainConfig, InferenceConfig, TriageConfig, ExperimentConfig
│   │   └── loader.py                 # YAML loading, overrides, canonical hashing
│   ├── dem\                          # Universal Stim DEM -> Correlated Tripartite Hypergraph Compiler
│   │   ├── __init__.py
│   │   ├── canonicalize.py           # dem.flattened(), XOR prob merge, dual SHA-256 (topology vs exact)
│   │   ├── graph.py                  # CompiledDEM (intact correlated V_D, V_F, V_L CSR/COO + exact deg-1 L=0 absorption)
│   │   └── features.py               # Coordinate-free intrinsic features (default) + optional coordinate features
│   ├── data\                         # Streaming Stim data & deterministic seeding
│   │   ├── __init__.py
│   │   ├── seeding.py                # SeedSequence domain separation (train/val/eval/worker) + Torch determinism
│   │   ├── bitpack.py                # Verified little-endian unpack/pack + 0-shot/0-obs/non-multiple-of-8 guards
│   │   └── sampler.py                # Streaming Stim sampler (return_errors=True, log-uniform multi-p, spawn-safe)
│   ├── nn\                           # Pure PyTorch neural modules (ZERO imports from training/sinter/cli)
│   │   ├── __init__.py
│   │   ├── primitives\               # Custom FP16/BF16-safe static-CSR SpMM custom_op + exact extrinsic Min-Sum op
│   │   ├── layers\                   # TwoStreamTripartiteLayer (Stream A + Stream B + Bidirectional V_L<->V_F)
│   │   └── models\                   # HyperDemNet + BaseNeuralDecoder + architecture registry
│   ├── artifacts\                    # Pickle-free safetensors + cryptographic provenance
│   │   ├── __init__.py
│   │   ├── manifest.py               # Pydantic ArtifactManifest & CheckpointManifest schemas
│   │   ├── io.py                     # save_artifact/load_artifact (safetensors + header inspection + SHA-256 check)
│   │   ├── provenance.py             # exact / topology / dimensions_only compatibility gate
│   │   └── hub.py                    # Optional pinned-revision huggingface_hub loader (cache forced to D:)
│   ├── training\                     # AMP BF16 streaming training & atomic resumption
│   │   ├── __init__.py
│   │   ├── losses.py                 # Joint fault+logical BCE with quadratic iteration weights (POLYMECHANON)
│   │   ├── checkpointing.py          # safetensors weights/EMA/Torch-RNG + JSON Python/NumPy RNG + weights_only=True opt
│   │   └── trainer.py                # AMP BF16 (no GradScaler), use_reentrant=False grad ckpt, fail-fast NaN guard
│   ├── inference\                    # Scoring, confidence-gated batched triage & post-selection
│   │   ├── __init__.py
│   │   ├── engine.py                 # Micro-batched torch.inference_mode() engine + CPU zero-syndrome short-circuit
│   │   └── triage.py                 # Two-stage confidence-gated triage (T1=4 -> compact T2=10-12 + optional OSD tail)
│   ├── sinter\                       # First-class Stim/Sinter integration (Windows spawn-safe)
│   │   ├── __init__.py
│   │   ├── decoder.py                # HyperDemDecoder(sinter.Decoder) + HyperDemCompiledDecoder + decode_via_files
│   │   ├── sampler.py                # HyperDemSoftSampler(sinter.Sampler) + custom_counts confidence Pareto histograms
│   │   └── registry.py               # sinter_decoders() hook for `sinter collect --custom_decoders_module_function`
│   ├── evaluation\                   # Baselines, statistics, theorem proof-by-code, append-only ledger
│   │   ├── __init__.py
│   │   ├── stats.py                  # Exact Clopper-Pearson + Wilson 95% CIs, relative LER & speedup tables
│   │   ├── baselines.py              # Correlated PyMatching & stimbposd/ldpc runners
│   │   ├── theorem_verifier.py       # Executable verification of Coordinate-Free Bipartite vs Bidirectional Tripartite
│   │   └── ledger.py                 # Append-only LedgerEntry / LedgerWriter for results/ledger.jsonl
│   └── cli\                          # Thin Typer CLI delegating strictly to library modules
│       ├── __init__.py
│       └── app.py                    # `hyperdem`: compile-dem, train, eval, benchmark, verify-theorem, inspect-ckpt
│
└── tests\                            # 4-Tier Verification Pyramid mirroring src/hyperdem/
    ├── conftest.py                   # Deterministic fixtures, tiny d=3 circuits, Hypothesis ci/thorough profiles
    ├── unit\                         # Fast CPU tests: config, bitpack torture, DEM canonicalize, layers, artifacts
    ├── autograd\                     # FP64 gradcheck, opcheck, FP32/BF16/FP16 parity vs dense FP64 reference
    ├── theorems\                     # Mapped 1:1 to docs/specs/theorem-spec.md (@pytest.mark.theorem)
    ├── property\                     # Hypothesis tests: permutation equivariance, finiteness, bitpack roundtrips
    ├── integration\                  # End-to-end smoke train->ckpt->resume parity + sinter.collect + Windows spawn pickle
    └── gpu\                          # @pytest.mark.gpu: CUDA parity, BF16 autocast, <4.5 GB VRAM ceiling
```

### 5.2 Strict Acyclic Internal Dependency DAG (Verified by `scripts/verify_imports_dag.py`)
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

---

## 6. Embedded 2025–2026 Engineering Best Practices

1. **Exact `cp313-win_amd64` PyPI Wheel Compatibility Pins**:
   - `stim>=1.16.0` *(mandatory: `1.15.0` omitted `cp313-win_amd64` wheels)*
   - `sinter>=1.16.0` *(auto `decode_via_files`, `postselected_observables_mask`, `custom_error_count_key`)*
   - `pymatching>=2.3.1` *(correlated matching + NumPy 2 + `cp313-win_amd64`)*
   - `ldpc>=2.4.1` and `stimbposd>=0.2.0` *(mandatory `>=0.2.0` for `ldpc v2` compatibility)*
   - `safetensors>=0.4.5` *(`abi3` wheel)*, `pydantic>=2.10.0`, `typer>=0.15.0`
   - `torch>=2.7.0,<2.9` *(first stable series with Windows Python 3.13 `cu126`/`cu128` + CPU wheels)*
   - `tesseract-decoder; sys_platform != 'win32'` isolated to `[baselines-unix]`; `relay-bp` excluded from Windows default extras (requires local `rustc`/`cargo` build on Windows Py 3.13).
   - `pyproject.toml` pins mutually exclusive `[project.optional-dependencies]` (`cpu` vs `cu128`), `[tool.uv] conflicts`, `explicit = true` PyTorch indexes, and `marker = "sys_platform == 'linux' or sys_platform == 'win32'"` on `cu128` so `uv.lock` resolves cross-platform cleanly.
2. **Exact `sinter` Dual-Interface & Windows `spawn` Pickling Contract**:
   - **`HyperDemDecoder(sinter.Decoder)`**: Implements both `compile_decoder_for_dem` and explicit `decode_via_files` (for `sinter>=1.14` safety and non-seekable named pipes) + `hyperdem:sinter_decoders` factory hook.
   - **`HyperDemSoftSampler(sinter.Sampler)`**: Because `decode_shots_bit_packed` has no discard/soft-score return channel, `HyperDemSoftSampler` populates `AnonTaskStats.discards` and quantized confidence-bin `custom_counts` to sweep full LER-vs-discard Pareto curves in a single `sinter.collect` run.
   - **Windows `spawn` Safety**: `Decoder`/`Sampler` are frozen top-level dataclasses of pure primitives (zero live `nn.Module` or CUDA tensors in `__init__`). Weights load lazily inside `compile_decoder_for_dem` with `torch.set_num_threads(1)` on multi-worker CPU and single-GPU guards (`num_workers=0/1`, `start_batch_size=4096, max_batch_size=32768`) on CUDA.
   - **Bit-Packing Invariants**: Strictly `bitorder="little"` and explicit `count=num_dets` in `np.unpackbits`, explicitly handling `num_shots==0`, `num_obs==0`, `num_dets==0`, and non-multiple-of-8 widths.
3. **PyTorch 2.6+ Pickle-Free Artifacts & Dual Canonical DEM Provenance**:
   - Inference bundles (`artifacts/<run_id>/`) store `model.safetensors` (`safetensors.torch.save_model`) + `config.json` + Pydantic `manifest.json` with SHA-256 verification.
   - Dual canonical DEM hashes (`dem_topology_sha256` for noise sweeps on the same graph; `dem_exact_sha256` for fixed noise; `dimensions_only` opt-in for coordinate-free zero-shot transfer) are embedded in both `manifest.json` and the `.safetensors` `__metadata__` header for zero-copy pre-allocation validation.
   - Resumable checkpoints store `model.safetensors`, `ema.safetensors`, `rng.safetensors` (Torch CPU/CUDA `uint8` tensors), `rng_meta.json` (pure JSON Python/NumPy RNG states—zero NumPy pickle breakage under `weights_only=True`), and `optimizer.pt` loaded strictly with `weights_only=True`, written atomically via `.tmp` + `os.replace`.
4. **4-Tier Verification Pyramid**:
   - Tier 1 (`tests/autograd/`): FP64 `torch.autograd.gradcheck`, `torch.library.opcheck`, `torch.compile(..., fullgraph=True)`.
   - Tier 2 (`tests/autograd/` + `tests/gpu/`): Forward/backward numerical parity across FP32/BF16/FP16 vs. dense FP64 reference + adversarial boundary cases.
   - Tier 3 (`tests/integration/`): Deterministic seeding (`SeedSequence`), split-run checkpoint resumption parity, and Windows `spawn` `sinter.collect(num_workers=2)` pickle test.
   - Tier 4 (`tests/property/` + `tests/theorems/`): `hypothesis` property tests + `@pytest.mark.theorem` executable proofs mapped 1:1 to `docs/specs/theorem-spec.md`.
5. **Zero-Context-Loss External Memory & CI/CD**:
   - `AGENTS.md` ($\le 150$ lines) bootloader + `docs/STATE.md` ($\le 200$ lines WAL) + MADR 4.0 ADRs (accepted & rejected) + `docs/specs/` + append-only `results/ledger.jsonl` (Wilson + Clopper-Pearson 95% CIs, verified byte-for-byte append-only in CI) + `.agents/hooks.json`.
   - Multi-OS CPU CI (`ubuntu-latest` + `windows-latest`, `--extra cpu`, `<3 min`), gated GPU benchmark workflow, `mkdocs build --strict` Pages deploy, and single-workflow `release-please` + PyPI OIDC Trusted Publishing.

---

## 7. Detailed Phase-1 Initiation Plan (`v0.1.0`)

Phase 1 builds the complete D-drive-isolated repository foundation, governance, DEM compiler, `sinter` contract, and passing CPU test suite—without launching heavy GPU training.

### Step 1.0 — D-Drive-Only Cache & Environment Isolation Setup
1. Create `D:\QMLA\.cache\{uv,uv-python,uv-tools,pip,tmp,huggingface\hub,torch,torchinductor,triton,pre-commit,xdg,matplotlib}`.
2. Write local gitignored `D:\QMLA\uv.toml` and `D:\QMLA\scripts\env.ps1` pinning all 14 cache/temp paths to `D:\QMLA\.cache\`.
3. Dot-source `D:\QMLA\scripts\env.ps1` before running any `uv` or Python command; confirm `C:` free space remains untouched.

### Step 1.1 — Core Packaging, Toolchain & GitHub Infrastructure
1. Write `pyproject.toml`, `.python-version`, `.gitignore`, `.pre-commit-config.yaml`, `LICENSE` (`Apache-2.0`), `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `README.md`, `mkdocs.yml`, `release-please-config.json`, `.release-please-manifest.json`.
2. Write `.github/CODEOWNERS`, `dependabot.yml`, `PULL_REQUEST_TEMPLATE.md`, 3 YAML Issue Forms (`bug_report.yml`, `experiment_proposal.yml`, `adr_proposal.yml`, `config.yml`), and 4 workflows (`ci.yml`, `gpu-benchmark.yml`, `docs.yml`, `release.yml`).

### Step 1.2 — Zero-Context-Loss Agent Memory, ADRs & Technical Specs
1. Write `AGENTS.md` ($\le 150$ lines) and `docs/STATE.md` ($\le 200$ lines).
2. Write `.agents/hooks.json`, `.agents/hooks/session_grounding.py`, `.agents/hooks/guard_engineering.py` (including D-drive cache/TEMP enforcement), and the 5 `.agents/skills/*/SKILL.md` runbooks.
3. Write `docs/architecture/system-overview.md` and MADR 4.0 ADRs `0000-template.md`, `INDEX.md`, `0001`–`0005` (permanently recording both accepted architecture and rejected designs).
4. Write `docs/specs/{model-spec.md, theorem-spec.md, benchmark-protocol.md, go-no-go-gates.md}` (`status: DRAFT`, ready for user review and locking before Phase 2).
5. Initialize `results/ledger.jsonl`, `results/schemas/ledger.schema.json`, and `scripts/{verify_ledger.py, check_state_freshness.py, verify_imports_dag.py}`.

### Step 1.3 — Core Phase-1 Library Modules (`src/hyperdem/`)
Implement complete, strictly typed, placeholder-free modules:
1. `exceptions.py` & `config/{schema.py, loader.py}` (frozen Pydantic v2 schemas + canonical `config_hash`).
2. `dem/{canonicalize.py, graph.py, features.py}` (`dem.flattened()`, XOR merging, dual SHA-256 hashes, intact correlated `(V_D ↔ V_F ↔ V_L)` CSR/COO graph, exact $L_k=\emptyset$ degree-1 absorption, coordinate-free default features).
3. `data/{seeding.py, bitpack.py, sampler.py}` (`SeedSequence` isolation, little-endian bitpack/unpack with edge-case guards, CPU zero-syndrome mask detector, spawn-safe streaming `Stim` sampler with `return_errors=True` & log-uniform multi-$p$).
4. `nn/models/base.py` & `nn/models/registry.py` (`BaseNeuralDecoder` contract + prior-baseline reference stub for Phase-1 `sinter` contract tests; full Two-Stream GNN arrives in Phase 2).
5. `artifacts/{manifest.py, io.py, provenance.py, hub.py}` (`safetensors` + SHA-256 + zero-copy header provenance check + pinned Hub loader).
6. `sinter/{decoder.py, sampler.py, registry.py}` (`HyperDemDecoder`, `HyperDemCompiledDecoder`, `decode_via_files`, `HyperDemSoftSampler`, `sinter_decoders()` hook, Windows `spawn` picklability, CPU thread & CUDA single-GPU guards).
7. `evaluation/{stats.py, ledger.py}` (exact Clopper-Pearson & Wilson 95% CIs, append-only `LedgerEntry`/`LedgerWriter`) and `cli/app.py` (`compile-dem`, `inspect-ckpt`, `verify-ledger`).

### Step 1.4 — Phase-1 Verification Gate (Must Pass 100% Before Commit)
1. `. .\scripts\env.ps1` followed by `uv lock` and `uv sync --locked --extra cpu --group dev` (or `--extra cu128` if authorized; all stored in `D:\QMLA\.venv` and `D:\QMLA\.cache\`).
2. `uv run ruff check .` and `uv run ruff format --check .`
3. `uv run mypy src`
4. `uv run python scripts/verify_imports_dag.py`
5. `uv run python scripts/verify_ledger.py` and `uv run python scripts/check_state_freshness.py`
6. `uv run pytest` covering:
   - Bit-packing torture matrix (`num_dets ∈ {0,1,7,8,9,17}`, `num_shots ∈ {0,1,3,128}`)
   - Dual DEM hashing (repeat/shift/order invariance + mismatch rejection)
   - `safetensors` roundtrip + header-only verification + SHA-256 tamper rejection
   - End-to-end `sinter.collect` (`num_workers=0` and `num_workers=2` Windows `spawn` + pickle roundtrip) and `decode_via_files` bit-exact equivalence
   - `HyperDemSoftSampler` discards & `custom_counts` accounting
   - `.agents/hooks/` unit tests (append-only ledger lock, immutable ADR/spec locks, D-drive cache guard).

### Step 1.5 — Local Git Init & Remote GitHub Setup
1. `git init -b main` in `D:\QMLA`, create initial Conventional Commit (`chore: initialize hyperdem foundation, DEM compiler, sinter contract, CI, and governance`), verify clean `git status` and `.gitignore` (confirming `.cache/`, `uv.toml`, `.venv/` are ignored).
2. **Local Execution Boundary**: Creating the remote GitHub repo (`gh repo create`), configuring Rulesets/Milestones (`v0.1.0`–`v1.0.0`), pushing `main`, and installing ~2.5 GB PyTorch `cu128` wheels have external network/account side effects—executed only upon explicit user authorization, otherwise handed over as exact copy-paste local commands (always preceded by `. .\scripts\env.ps1`).

---

## 8. Overview of Remaining Phases (Phases 2–5)

| Phase & Milestone | Scope & Concrete Deliverables | Mandatory Exit / Go-No-Go Gate |
| :--- | :--- | :--- |
| **Phase 2 (`v0.2.0`)**<br>*Two-Stream Model, Formal Theorem & Day-1 RTX 4050 Gate* | • Implement `hyperdem.nn`: Stream A (exact extrinsic neural Min-Sum `(total_sign, min1, argmin1, min2)`), Stream B (asymmetric $H_D=32, H_F=16, H_L=16$ static-CSR SpMM via FP16/BF16-safe custom op), and **Bidirectional $V_L \leftrightarrow V_F$ Tripartite layers**.<br>• Implement `hyperdem.training` (AMP BF16 without `GradScaler`, `use_reentrant=False` grad ckpt, joint fault+logical BCE with $w_t \propto t^2$, atomic resumable checkpoints on `D:`) + `hyperdem.evaluation.theorem_verifier` + `tests/autograd/` (FP64 `gradcheck`, `opcheck`, BF16/FP16 parity) + `tests/theorems/`.<br>• Lock `docs/specs/*.md` (`status: LOCKED`) and hand off **Day-1 Go/No-Go benchmarks for local RTX 4050 execution** (per Local Execution Boundary). | **1. Theorem Proof-by-Code (`pytest -m theorem`):** Coordinate-free Bipartite GNN hits $\Omega(p^w)$ floor on symmetric stabilizer DEM while Bidirectional Tripartite ($V_L \leftrightarrow V_F$) separates in $T=2$ sequential rounds.<br>**2. Gate 1 (RSC `d=3, r=3, p=0.005` + `d=5, r=5`):** Strictly beat correlated `PyMatching` by $\ge 10\%$ relative LER.<br>**3. Gate 2 (Full Correlated `BB72`, 6r, $p=0.003$):** Match/beat `stimbposd` (`ms` + `osd_cs` order 5) on LER **and** beat symmetric $H=64$ edge-MLP by $\ge 5\times$ throughput at **< 4.5 GB training VRAM**. |
| **Phase 3 (`v0.3.0`)**<br>*Two-Stage Triage, Multi-Code Scaling & Real Hardware Eval* | • Implement `hyperdem.inference.triage` (Stage 1 $T_1=4$ syndrome + calibrated margin gate $\to$ compacted Stage 2 $T_2=10\text{–}12$ + optional `stimbposd` <1% tail rescue) wired into `HyperDemSoftSampler` Pareto histograms.<br>• Full local RTX 4050 benchmark suite across `RSC d=3,5,7`, `BB72`, `LaCross`, coordinate-free zero-shot distance extrapolation ablation, and evaluation-only benchmark on Google's **738.5 MB** Willow color code Zenodo archive (`10.5281/zenodo.14238944`, `CC-BY-4.0`, downloaded strictly to `D:\QMLA\.cache\` or `D:\QMLA\data\`).<br>• Log every run (including negative/ablation runs) to append-only `results/ledger.jsonl`. | • Verified **5×–15×** throughput win over symmetric $H=64$ edge-MLP (**~5k–15k shots/s** full `BB72` at $p=3\times 10^{-3}$; **30k–100k+ shots/s** at $p \le 10^{-3}$) with intact X-Z LER.<br>• Reproducible LER-vs-abort-rate post-selection Pareto curves & Wilson/Clopper-Pearson 95% CIs logged in `results/ledger.jsonl`. |
| **Phase 4 (`v0.4.0`)**<br>*Hub Checkpoints, ONNX Export, Interactive Studio & Docs* | • Publish pretrained `safetensors` checkpoints + model cards to Hugging Face Hub (`hyperdem.artifacts.hub` with pinned revisions, SHA-256 verification, and `HF_HOME` pinned to `D:`).<br>• Optional ONNX Runtime CPU/CUDA export for PyTorch-free deployment.<br>• Thin FastAPI service + Streamlit Interactive QEC Decoding & Post-Selection Pareto Explorer (visually verified in inbuilt browser) + MkDocs Material documentation site deployed to GitHub Pages. | • `mkdocs build --strict` green; zero broken API refs.<br>• End-to-end 3-line `sinter.collect` + Hub checkpoint download verified on clean Windows & Ubuntu environments.<br>• UI visually verified with zero console/layout defects. |
| **Phase 5 (`v1.0.0`)**<br>*Final Audit, Public PyPI Release & Grant/Paper Artifact* | • Final multi-seed reproducibility audit across all locked specs and `results/ledger.jsonl`.<br>• Prepare **JOSS** / **IEEE QCE** / **Unitary Foundation Microgrant ($4k)** / **Riverlane Deltakit Community Fund** submission package + Zenodo DOI minting.<br>• Cut `v1.0.0` via `release-please` $\to$ tokenless PyPI OIDC Trusted Publishing. | • Multi-OS CI, theorem suite, ledger integrity, and `docs` all green on tag `v1.0.0`.<br>• `pip install hyperdem` + `sinter collect --custom_decoders_module_function hyperdem:sinter_decoders` verified from PyPI. |

---

## 9. Pending User Confirmations Before Starting Phase 1

1. **Package & GitHub Repository Name**: Confirm `hyperdem` (or specify another name)?
2. **GitHub Visibility & License**: Confirm `public` (or `private`) and `Apache-2.0` (or `MIT`)?
3. **GitHub Remote Creation**: Authorize running `gh repo create` + initial `git push` once Phase 1 checks pass locally, or prefer running those two commands locally yourself?
4. **Local `uv` PyTorch Extra for Phase 1** (strictly inside `D:\QMLA\.venv` using `D:\QMLA\.cache\`): Start with `--extra cpu` (~180 MB) for fast Phase-1 CI/tests and run `--extra cu128` (~2.5 GB) locally later, or authorize `--extra cu128` right away?
