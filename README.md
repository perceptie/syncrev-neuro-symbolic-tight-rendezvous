# SyncRev-V3: Neuro-Symbolic Graph-Attention Coalition Scheduling and Soft-Cost Hazard Routing for Resilient Multi-Robot Tight Rendezvous

Official code, C++17 native extensions, symbolic and Monte Carlo proof verifiers, exported pure-NumPy flagship checkpoints, aggregated experimental datasets, reproducible figure sources, and Online Technical Supplement accompanying the manuscript:

> **Neuro-Symbolic Graph-Attention Coalition Scheduling and Soft-Cost Hazard Routing for Resilient Multi-Robot Tight Rendezvous**  
> Zixi Wang and Weimin Wu  
> *State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, College of Control Science and Engineering, Zhejiang University, Hangzhou 310027, China*

---

## Repository Structure

```text
.
├── code/
│   ├── Makefile                # Native C++17 build (cosy_ops.so, gate_paths.so) and automated test suite (74 tests)
│   ├── syncrev/                # Core SyncRev-V3 package (environment, HGCM, CoSy, TGSR, actor/critic, routing, 3D PyBullet)
│   ├── experiments/            # Training, core/scale/corridor/3D PyBullet evaluation, stress, probe, latency, and analysis runners
│   ├── dispatch/               # Multi-controller matrix, probe, exclusive timing/parity, and parallel analysis runners
│   └── tests/                  # Automated verification suite (unit and integration tests)
├── theory/
│   ├── verify_v3_theory.py     # 26/26 SymPy zero-residual identities + 10,000 random graph + 100,000-path Monte Carlo checks
│   └── verify_v2_theory.py     # Shared symbolic/Monte Carlo verification helper for Theorems 1, 3, and 4
├── data/
│   ├── complexity.json         # Five-scale actor/critic parameter and FLOP tables (10x20 to 150x500)
│   ├── selected_sparse.json    # Disjoint validation selection locking (K=16, ETA)
│   ├── stress/stress_960.json  # 960-run direct liveness stress records (720/720 Makespan full returns)
│   ├── push_training/          # Trained neural push gates (learned_hard / learned_soft x seeds 11, 22, 33)
│   └── analysis/               # Complete aggregated descriptive/paired statistics, curves, sweeps, probe, latency, and parity JSONs
├── models/                     # 15 exported pure-NumPy flagship actors (zero-Torch deployment ready)
│   ├── tgsr_mixed/             #   TGSR-Mixed (U), seeds 11, 22, 33, 44, 55
│   ├── tgsr_mixed_strict/      #   TGSR-Mixed-Strict (S), seeds 11, 22, 33, 44, 55
│   └── tgsr_strict_h/          #   TGSR-Strict-H (H*), seeds 11, 22, 33, 44, 55
├── figures/                    # All 8 main figures + Graphical Abstract (PDF, PNG, editable PPTX, YAML specs, Blender 5.2 assets, Matplotlib scripts)
├── supplementary/
│   ├── supplement.pdf          # Online Technical Supplement (Proofs A.1–A.5, Algorithms S1–S2, Tables S1–S5)
│   ├── supplement.tex          # LaTeX source for the Online Technical Supplement
│   └── highlights.txt          # Manuscript highlights
├── requirements.txt            # Python package requirements
├── CITATION.cff                # Citation metadata
├── LICENSE                     # MIT License
└── SHA256SUMS                  # SHA-256 checksums for all tracked release files
```

---

## Quick Verification

### 1. Verify Release Integrity

```sh
shasum -a 256 -c SHA256SUMS
```

### 2. Verify Formal Proofs (26/26 SymPy Identities + 10,000 Random Graphs + 100,000-Path Monte Carlo)

```sh
python3 theory/verify_v3_theory.py
```

### 3. Build C++17 Native Extensions and Run the 74-Test Suite

Requires Python 3.11+ with dependencies from `requirements.txt` (`numpy`, `scipy`, `sympy`, `torch`, `pybullet`, `pulp`) and a C++17 compiler (`g++` or `clang++`).

```sh
make -B -C code native
make -C code test
```

*(Note: on macOS SDKs with zlib/stdio macro collisions when building PyBullet 3.2.7 from source, pass `CFLAGS="-include stdio.h"`.)*

### 4. Re-Render Quantitative Figures Directly from Released Datasets

All quantitative plots (`figures/build_fig4.py` through `figures/build_fig8.py`) read directly from `data/` (supporting both `.json` and `.json.gz`):

```sh
python3 figures/build_fig4.py
python3 figures/build_fig5.py
python3 figures/build_fig6.py
python3 figures/build_fig7.py
python3 figures/build_fig8.py
```

---

## Full Experimental Reproduction

The flagship 3D PyBullet evaluation (`code/experiments/run_v3_pybullet.py`) loads exported pure-NumPy checkpoints (`.npz`) from `models/` and asserts at runtime that PyTorch is never imported.

```sh
export PYTHONPATH=code

# 1. Direct 960-run liveness stress verification (Theorems 2 and 4)
python3 code/experiments/stress_v3.py --workers 6 --out runs/stress/stress_960.json

# 2. From-scratch CTDE PPO training (240 updates, 12 parallel envs, AdamW lr=1.5e-4 cosine to 0.1x)
python3 code/experiments/run_v3_train.py --devices cuda:0 cuda:1 --out runs

# 3. Core blind evaluation, disjoint sparse selection (150001–150010), and blind scaling (10x20–150x500)
python3 code/experiments/run_v3_core_eval.py --device cuda:0 --out runs

# 4. Extended 5-controller shared-corridor matrix, attention probes, zero-Torch 3D PyBullet, and exclusive GPU timing
python3 code/dispatch/matrix.py --help
python3 code/dispatch/probe.py --help
python3 code/dispatch/stable.py --help
python3 code/dispatch/final_analysis.py --help
```

Additional raw per-mission rollout logs and intermediate PyTorch training checkpoints are available from the corresponding author upon reasonable request.

---

## License

This project is released under the [MIT License](LICENSE).
