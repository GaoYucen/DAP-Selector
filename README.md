# DAP-Selector: Safe Search and Pre-Propagation Budget Routing for Social Crowdsensing

Official C++17 / Python implementation for the IEEE Transactions on Mobile Computing (TMC) manuscript:

> **DAP-Selector: Safe Search and Pre-Propagation Budget Routing for Social Crowdsensing**  
> Yucen Gao, Jingli Huang, Ziyi Meng, Jianxiong Guo, Xiaofeng Gao\*, Xiaochun Yang, and Guihai Chen

## Overview

**DAP-Selector** (*Demand-Aware Pre-routed Selector*) solves the **Effective Coverage Maximization (ECM)** problem for socially expanded mobile crowdsensing by decoupling combinatorial exactness from Monte Carlo sampling control:

1. **Demand-Aware Direct-and-Propagated Proposal (`H = X + AX`)**: Native C++17 computation (`< 1 ms`) preserving regional demand scale $d_i$ without demand-erasing normalization, followed by residual-demand greedy initialization $S^{(0)}$.
2. **Pre-Propagation RL Budget Router (`PreQ`)**: A lightweight 5-seed policy-gradient MLP (`< 0.05 ms`) that routes the single-shot Monte Carlo world budget $W^* \in \{0, 16, 32, 64, 112\}$ from 16 zero-simulation features prior to live-edge simulation, eliminating multi-stage re-scanning overhead.
3. **`PIICmax` Lossless Grouped Safe Pruning**: A 3-group saturation partition $\mathcal{P}_{\mathrm{PIICmax}}=(G_0,G_1,G_2)$ with event-driven $O(1)$ updates that prunes **93.02%** of exact candidate evaluations with **0% output discrepancy** relative to exhaustive swap search.
4. **Offline Paired Empirical Bernstein Audit**: Certifies one-sided coverage loss relative to a 112-world reference solution on independent common worlds (`15/16` confirmation graphs certified within `0.20 pp` at 95% confidence).

## Repository Structure

```text
.
├── Makefile                       # Cross-platform C++17 build (Linux .so / macOS .dylib)
├── requirements.txt               # Minimal Python dependencies (numpy, pandas, matplotlib)
├── cpp/                           # C++17 -O3 kernels (PIICmax, CELF/CELF++, IMM/OPIM-C, OneRound-BwA, Audit)
├── np_core.py                     # Cross-platform ctypes bridge & 16-d PreQ feature extractor
├── design.py                      # Stratified live-edge world sampler
├── bench_realistic19.py           # Main 4-regime benchmark + PreQ router (Tables 2, 3, 4, 5)
├── add_celfpp19.py                # Exact CELF++ (WWW'11) evaluation
├── run_published_baselines19.py   # Random, DegreeGreedy, CoverageGreedy, FastSelector, KTVoting, IMM, OPIM-C
├── run_recent_baselines19.py      # PIANO (IEEE TCSS'23) & OneRound-BwA (ACM SIGKDD'26)
├── run_dqnselector19.py           # DQNSelector (ACM SIGIR'24)
├── run_tmc_diagnostics19.py       # Latency breakdown, 10x10 Urban-Skew heatmap, and dynamic link-churn tests
├── plotting/make_figures.py       # Reproduces paper Figs. 3, 4, 5, and 6 directly from results/
└── results/                       # Pre-computed benchmark CSV/NPZ outputs matching the paper
```

## Quick Start

### 1. Install Dependencies & Build C++17 Kernels

Tested on Linux (`g++` / `clang++`) and macOS ARM (`clang++`):

```bash
pip install -r requirements.txt
make
```

### 2. Reproduce All Paper Figures Immediately (from `results/`)

```bash
python3 plotting/make_figures.py
```

This generates `figures/pareto_tradeoff.pdf` (Fig. 3), `figures/pruning_and_routing.pdf` (Fig. 4), `figures/regional_fulfillment_tmc.pdf` (Fig. 5), and `figures/robustness_and_audit.pdf` (Fig. 6).

### 3. Reproduce Full Experiments from Scratch

1. Download `dap_selector_datasets.tar.gz` (64 real-world Gowalla & Brightkite graphs partitioned into `train/`, `fresh/`, and `confirm/`) from the **GitHub Releases** page and extract it in the repository root:
   ```bash
   tar -xzf dap_selector_datasets.tar.gz
   ```
2. Run the single-threaded C++17 benchmarks (`OPENBLAS_NUM_THREADS=1`):
   ```bash
   OPENBLAS_NUM_THREADS=1 python3 bench_realistic19.py
   OPENBLAS_NUM_THREADS=1 python3 add_celfpp19.py
   OPENBLAS_NUM_THREADS=1 python3 run_published_baselines19.py
   OPENBLAS_NUM_THREADS=1 python3 run_recent_baselines19.py
   OPENBLAS_NUM_THREADS=1 python3 run_dqnselector19.py
   OPENBLAS_NUM_THREADS=1 python3 run_tmc_diagnostics19.py
   ```

## Citation

If you find this code or benchmark useful, please cite our conference paper and journal extension:

```bibtex
@inproceedings{gao2024dqnselector,
  title     = {Effective Coverage Maximization in Socially Expanded Spatial Crowdsourcing},
  author    = {Gao, Yucen and Guo, Jianxiong and Gao, Xiaofeng and Yang, Xiaochun and Chen, Guihai},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)},
  pages     = {1391--1400},
  year      = {2024}
}
```
