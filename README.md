<p align="center">
  <img src="assets/logo.png" alt="tt-abiogenesis — Computational Origin-of-Life on Dual Tenstorrent Grayskull" width="100%"/>
</p>

# `tt-abiogenesis` — Dual Tenstorrent Grayskull Computational Origin-of-Life (Abiogenesis) DNA/RNA Research Platform

[![Hardware: Dual Tenstorrent Grayskull](https://img.shields.io/badge/Hardware-Dual%20Grayskull%20e150%20%2B%20e75%20(196%20Cores)-f78166?style=for-the-badge)](diagrams/02_dual_grayskull_sharding.png)
[![C++20 + RISC-V Tensix](https://img.shields.io/badge/Stack-C%2B%2B20%20%2B%20Bare--Metal%20RISC--V%20Tensix-58a6ff?style=for-the-badge)](diagrams/03_riscv_tensix_l1_kernels.png)
[![Verified Parity](https://img.shields.io/badge/Silicon%20PCC-0.9982%20--%201.0000-3fb950?style=for-the-badge)](plots/01_riscv_kernel_fusion_speedup.png)
[![ASan + UBSan](https://img.shields.io/badge/ASan%20%2B%20UBSan-60%2F60%20PASS%20(0%20Leaks)-bc8cff?style=for-the-badge)](diagrams/05_verification_adversarial_loop.png)
[![Ratatui TUI](https://img.shields.io/badge/TUI-Ratatui%200.30.2%20%2B%20C99%20FFI-39c5cf?style=for-the-badge)](diagrams/06_ten_paper_ratatui_architecture.png)
[![License: MIT](https://img.shields.io/badge/License-MIT-d29922?style=for-the-badge)](LICENSE)

**`tt-abiogenesis` v2.2** is a polyglot (**C++20 + Bare-Metal RISC-V Tensix + C99 FFI + Rust Ratatui TUI**) computational origin-of-life (abiogenesis) research platform engineered for **Dual Tenstorrent Grayskull ASICs** (**Grayskull e150: 108 RISC-V Tensix cores** + **Grayskull e75: 88 RISC-V Tensix cores** = **196 Tensix cores, 196 MB on-chip L1 SRAM, 16 GB LPDDR4**), synthesizing best-of-breed algorithms from **10 landmark peer-reviewed papers** in computational abiogenesis and RNA biophysics.

By recasting six foundational mathematical models of prebiotic DNA/RNA chemistry and evolution—plus **per-experiment Evolutionary Search, OS-entropy Randomization, Dual-Grayskull Monte-Carlo Ensembles, and a live DNA Saturation & Streaming Burn-In Profiler**—into **32×32 BFLOAT16 tile matrix multiplications (HiFi4)** and **four custom bare-metal RISC-V Tensix L1 SRAM fused kernels**, `tt-abiogenesis` achieves up to **8,597 Million DNA pairs/sec (`8.81 TFLOPS`, `550.2 Gbp-pairs/sec`, `119.4 Mpairs/s/W`) at Dual-Grayskull saturation** (`3,828 Mpairs/s` / **`629.7×` AVX2 CPU** on fused 4-mer Homology + L1 Filter; `45.5 kStrands/s` on DNA BP-Fold), **3.28× single-pass L1 kernel fusion speedups** with **0.999951–1.000000 Pearson correlation (PCC)** against FP32 CPU references, **60/60 ASan+UBSan adversarial tests**, live **8-tab Ratatui terminal dashboards** (with real-world `--fasta` import, continuous Burn-In sparklines, and one-key JSON/CSV snapshot export) driven directly by physical dual-Grayskull silicon, and **zero PCIe AER hardware errors**.

---

## Table of Contents

1. [Scientific Scope & 10-Paper Literature Synthesis](#1-scientific-scope--10-paper-literature-synthesis)
2. [System Architecture & Diagrams](#2-system-architecture--diagrams)
3. [Hardware Target & Dual-Grayskull 196-Core Execution Model](#3-hardware-target--dual-grayskull-196-core-execution-model)
4. [The Six Abiogenesis Research Modules (Mathematical Formulations)](#4-the-six-abiogenesis-research-modules-mathematical-formulations)
5. [Four Custom Bare-Metal RISC-V Tensix L1 SRAM Kernels](#5-four-custom-bare-metal-risc-v-tensix-l1-sram-kernels)
6. [Empirical Hardware Benchmarks & Scientific Results](#6-empirical-hardware-benchmarks--scientific-results)
7. [Interactive Ratatui Rust TUI Workbench (`tt-abio-tui`)](#7-interactive-ratatui-rust-tui-workbench-tt-abio-tui)
8. [Adversarial Bug Hunt & Enhancement Sweep Report](#8-adversarial-bug-hunt--enhancement-sweep-report)
9. [Build, Verification & CLI Reference](#9-build-verification--cli-reference)
10. [Repository Layout](#10-repository-layout)
11. [Reproducing All Datasets, Plots & Diagrams](#11-reproducing-all-datasets-plots--diagrams)

---

## 1. Scientific Scope & 10-Paper Literature Synthesis

How did disordered prebiotic pools of short nucleic acid oligomers (RNA/DNA) transition into self-replicating, structurally folded, error-tolerant catalytic networks on the early Earth? `tt-abiogenesis` v2.0 distills and integrates core mathematical mechanisms from **10 landmark peer-reviewed papers** (full equations & derivations in [`docs/LITERATURE_SYNTHESIS.md`](docs/LITERATURE_SYNTHESIS.md)):

| # | Peer-Reviewed Paper | Core Insight Integrated into `tt-abiogenesis` v2.0 |
|---|---|---|
| **1** | **Eigen (1971)**, *Naturwissenschaften* 58, 465–523 | Quasispecies mutant-cloud selection & analytical error catastrophe $\mu_{\text{crit}} \approx \ln(\sigma)/L$ (**Module 2**, RISC-V Kernel #2). |
| **2** | **Eigen & Schuster (1977)**, *Naturwissenschaften* 64, 541–565 | Cyclic cooperative **hypercycles** ($A \to B \to C \to A$) breaking the single-strand information barrier (**Module 3C**). |
| **3** | **Zuker & Stiegler (1981)**, *Nucleic Acids Res.* 9(1), 133–148 | Length-dependent hairpin loop initiation penalties $\Delta G_{\text{hp}}(l)$ and GNRA tetraloop bonus (`-2.2 kcal/mol`) (**Module 1**). |
| **4** | **Kauffman (1986)**, *J. Theor. Biol.* 119(1), 1–24 | Percolation phase transition into collectively autocatalytic polymer networks (**Module 3**, RISC-V Kernel #3). |
| **5** | **McCaskill (1990)**, *Biopolymers* 29(6–7), 1105–1119 | Exact log-sum-exp **equilibrium partition function** $Q(i,j)$ yielding $\Delta G_{\text{ens}}$, $p_{\text{MFE}}$, and ensemble defect (**Module 1**). |
| **6** | **Schuster, Fontana, Stadler & Hofacker (1994)**, *Proc. R. Soc. B* 255, 279–284 | Percolating **RNA neutral networks**: Dual-Grayskull 1-mutant landscape explorer computing robustness $\rho$ & evolvability $\epsilon$ (**Module 6**). |
| **7** | **Mathews, Disney, Childs, Schroeder, Zuker & Turner (2004)**, *PNAS* 101(19), 7287–7292 | Full **6×6 Turner 2004 nearest-neighbor stacking $(\Delta H^\circ, \Delta S^\circ)$** table with exact $\Delta G(T) = \Delta H^\circ - T\Delta S^\circ$ scaling (**Module 1**). |
| **8** | **Hordijk & Steel (2004)**, *J. Theor. Biol.* 227(4), 451–461 | Exact polynomial-time **maxRAF**, **maxCAF** (bootstrap gap `RAF − CAF`), and minimal **irreducible RAF (`irrRAF`)** core extraction (**Module 3**). |
| **9** | **Vaidya, Manapat, Chen, Xulvi-Brunet, Hayden & Lehman (2012)**, *Nature* 491, 72–77 | Cooperative cross-catalytic RNA networks kinetically outcompeting isolated selfish loops (`201.7×` advantage on Grayskull Kernel #3, **Module 3C**). |
| **10** | **Damer & Deamer (2020)**, *Astrobiology* 20(4), 429–452 *(+ **Rosenberger et al., Phys. Rev. X 2021** / **Toyabe & Braun 2019**)* | Hot-spring **lipid protocell compartmentalization**, **duplex $T_m$ product-inhibition melting**, and **templated cooperative overlap ligation** (**Module 5**). |

| # | Research Module | Mathematical Model | Tensix Hardware Mapping |
|---|---|---|---|
| **1** | **Thermodynamic Folding (`BP-Fold`)** | Turner 2004 6×6 stacking + Zuker hairpin penalties + GNRA bonus + exact McCaskill log-$Q$ partition function | HiFi4 Matmul $C = (E W_{\text{bp}}) E^T$ + **RISC-V Kernel #1** (`bp_boltzmann`) + Depth-4 Dual-CQ Waves |
| **2** | **Information Preservation (`Eigen-QS`)** | Manfred Eigen's quasispecies replicator $\mathbf{x}(t+1) = Q(\mu)\operatorname{diag}(\mathbf{f})\mathbf{x}(t)/\bar{f}$ & error threshold | Exact Hamming $D = L - S S^T$ via HiFi4 Matmul + Lockstep Dual-Card $\mu$-sweep + **RISC-V Kernel #2** |
| **3** | **Autocatalytic Closure (`Kauffman-RAF` + `Vaidya Race`)** | Hordijk-Steel maxRAF/maxCAF/irrRAF + coupled mass-action ODEs + Vaidya cooperative vs selfish race | Template complementarity $F_{\text{3mer}} R_{\text{3mer}}^T$ + Dual-Card concurrent sweep + **RISC-V Kernel #3** |
| **4** | **Ancestral Motif & Homology (`Kmer-Homology`)** | All-vs-all 3-mer (64-D) / 4-mer (256-D) L2 cosine similarity + exact Smith-Waterman + motif scan | 58%/42% Row-Sharded Dual-Card HiFi4 Matmul $S = X X^T$ + **RISC-V Kernel #4** + Single-Buffer D2H |
| **5** | **Hot-Spring Wet-Dry Protocells (`WetDry-Sim`)** | Wet (308 K) folding/hydrolysis + Dry (353 K) templated ligation + duplex $T_m$ melting + lipid vesicles | Full-population Dual-Card 196-core `BP-Fold` fitness evaluation per cycle across 32+ epochs |
| **6** | **RNA Neutral Networks (`Neutral-Net`)** | Schuster et al. (1994) 1-mutant genotype-phenotype neighborhood: base-pair distance, $\rho$, $\epsilon$ | Full 1-mutant neighborhood folded concurrently across Dual Grayskull 196 cores (`23.6 ms` / 120 mutants) |
| **7** | **Monte-Carlo & Evolutionary Search (`MC / Evo`)** | Randomized multi-world ensembles (Mean, 95% CI, P5/P50/P95, $P_{\text{phase}}$) + per-experiment Evolutionary Search (`(1+16)-ES`, SA, Adaptive Walks) | Batched $M \times 16$ Monte-Carlo folds & parallel `(1+16)-ES` mutation batches sharded 58%/42% across 196 cores |
| **8** | **DNA Silicon Saturation (`DNA Sat`)** | Sustained hardware-saturation throughput across DNA 4-mer Homology, DNA BP-Fold Boltzmann, and 1-Hot Pairwise Hamming (`Mpairs/s`, `Gbp/s`, `TFLOPS`, `Mpairs/s/W`) | Pipelined lockstep Dual-CQ waves (`e75` + `e150`) driving 196 Tensix cores to 1202/1000 MHz saturation (`8.60 Bpairs/s`, `8.81 TFLOPS`, `AER=0`) |

> **Research Integrity & Biosecurity Note:** `tt-abiogenesis` is a strictly theoretical, computational origin-of-life and biophysical mathematics simulator operating exclusively on synthetic random/hydrothermal nucleotide pools and abstract canonical structural motifs (e.g., GNRA tetraloops, GC hairpins, proto-tRNA T-loops, and theoretical 7-nt hammerhead core patterns). It contains no pathogenic sequences, no wet-lab synthesis protocols, and no dual-use biological design tooling.

---

## 2. System Architecture & Diagrams

All architecture, dataflow, kernel, and verification diagrams live in [`diagrams/`](diagrams/README.md) as both editable Mermaid sources (`.mmd`) and high-resolution rendered PNGs (`.png`).

### 2.1 End-to-End Platform Architecture
![System Architecture](diagrams/01_system_architecture.png)

### 2.2 Computational Abiogenesis Research Pipeline
![Abiogenesis Research Pipeline](diagrams/04_abiogenesis_research_pipeline.png)

### 2.3 10-Paper Synthesis & Ratatui Rust TUI Architecture
![10-Paper Synthesis & Ratatui TUI](diagrams/06_ten_paper_ratatui_architecture.png)

---

## 3. Hardware Target & Dual-Grayskull 196-Core Execution Model

All hardware benchmarks and parity audits in this repository were executed directly on live physical dual-card Tenstorrent silicon:

| Device | Board Model | Tensix Grid | Active Cores | On-Chip L1 SRAM | AI Clock (Active) | PCIe Topology | Idle / Load Temp | Idle / Load Power | PCIe AER Errors |
|---|---|---|---|---|---|---|---|---|---|
| **`dev0`** | Tenstorrent **Grayskull e150** (`0x1e52:0xfaca`, subsys `0x0003`) | `12 × 9` | **108 cores** | 108 MB | **1202 MHz** | `0000:01:00.0` (Gen4×16) | 24.3 °C / 30.0 °C | 15.0 W / 43.0 W | **0** |
| **`dev1`** | Tenstorrent **Grayskull e75** (`0x1e52:0xfaca`, subsys `0x0007`) | `11 × 8` | **88 cores** | 88 MB | **1000 MHz** | `0000:10:00.0` (Gen3×4) | 34.9 °C / 39.0 °C | 15.0 W / 26.0 W | **0** |
| **Combined** | **Heterogeneous Dual-Grayskull** | — | **196 cores** | **196 MB L1** | — | Dual-ASIC Lockstep | ≤ 39.0 °C | **69.0 W Peak** | **0** |

### Heterogeneous 58% / 42% Single-Thread Dual-CQ Overlap
Because the e150 provides 108 Tensix cores @ 1202 MHz (~58% of aggregate compute) while the e75 provides 88 Tensix cores @ 1000 MHz (~42%), `TTAbioBackend` shards sequence batches, homology matrix rows, quasispecies $\mu$-points, and Kauffman RAF density points using a **tile-aligned 58% / 42% split**:

1. **Zero Thread-Safety Races in `tt-metal v0.55.0`:** Rather than spawning competing host threads into `tt-metal`'s device allocator, a single host coordinator enqueues the **e75 (Card 1) command queue FIRST** (non-blocking async dispatch), and **immediately enqueues e150 (Card 0)** before synchronizing. Both ASICs execute simultaneously across all 196 Tensix cores!
2. **Process-Wide `flock()` UMD Safety Lock:** Acquires an exclusive non-blocking lock on `/tmp/grayskull_tt_metal_umd.lock` before opening `/dev/tenstorrent/{0,1}`, preventing concurrent UMD/KMD corruption.
3. **Lock-Free Sysfs Telemetry:** Reads `/sys/class/tenstorrent/tenstorrent!{0,1}` HWMON and PCIe AER counters directly without spawning `tt-smi` or contending with device I/O.

![Dual-Grayskull 196-Core Sharding](diagrams/02_dual_grayskull_sharding.png)

---

## 4. The Six Abiogenesis Research Modules (Mathematical Formulations)

### Module 1: `BP-Fold` — Base-Pair Contact Maps, Boltzmann Weights & Helical Stacking DP
Each nucleotide $b_i \in \{A, C, G, U/T\}$ is encoded into a 32-aligned one-hot tile matrix $E \in \{0,1\}^{L_{\text{pad}} \times 32}$. Base-pair hydrogen-bond affinities are stored in a persistent on-device $32 \times 32$ tile $W_{\text{bp}}$ ($G\equiv C: 3.0$, $A=U/T: 2.0$, RNA-only $G\cdot U$ wobble: $1.0$, DNA $G\cdot T: 0.0$):
$$C = (E \cdot W_{\text{bp}}) \cdot E^T \in \mathbb{R}^{L_{\text{pad}} \times L_{\text{pad}}}, \qquad P_{ij} = \exp\left(C_{ij} \cdot \beta_{\text{eff}}\right) \cdot M_{\text{hairpin}}(i, j)$$
where $\beta_{\text{eff}} = \operatorname{clamp}\left(\frac{1}{R T}, 0.01, 8.0\right)$ prevents BF16 exponential overflow even under adversarial temperatures, and $M_{\text{hairpin}}(i, j) = \mathbf{1}[|i-j| > 3]$ enforces RNA/DNA steric hairpin loop constraints. The host pairs the silicon Boltzmann partition sum $Z = \sum_{i<j} P_{ij}$ with an exact stack-safe iterative **Nussinov + Nearest-Neighbor Helical Stacking DP** yielding minimum free energy proxy (MFE), paired fraction, stem-loop count, and balanced dot-bracket secondary structures.

### Module 2: `Eigen-QS` — Quasispecies Replicator Dynamics & Error Catastrophe
Given a cloud of $N$ genotypes of length $L$ encoded as flat one-hot tiles $S \in \{0,1\}^{N_{\text{pad}} \times \operatorname{align}_{32}(4L)}$, the exact pairwise Hamming distance matrix is computed on Grayskull via a single HiFi4 matrix multiplication:
$$D_H = L - S \cdot S^T, \qquad (D_H)_{ii} \equiv 0$$
From $D_H$, the Jukes-Cantor per-base copying fidelity matrix $Q_{ij}(\mu) = (1 - \mu)^{L - d_{ij}}(\mu/3)^{d_{ij}}$ (with off-cloud mutational leakage conserved into the distant mutant cloud) drives multi-generation replicator selection:
$$\mathbf{x}(t+1) = \operatorname{ReLU}\!\left(\frac{Q(\mu)\operatorname{diag}(\mathbf{f})\,\mathbf{x}(t)}{\bar{f}(t)} - \delta\,\mathbf{x}(t)\right)$$
Sweeping $\mu$ across 21 mutation rates concurrently across both cards pinpoints the sharp **Eigen Error Catastrophe** where the master sequence collapses into random sequence space near the analytical prediction $\mu_{\text{crit}} = \frac{\ln \sigma}{L}$.

### Module 3: `Kauffman-RAF` — Reflexively Autocatalytic & Food-Generated Sets
Template-binding catalysis affinities between $N$ oligomers are scored via forward vs. reverse-complement 3-mer spectral hybridization ($K \propto \operatorname{thresh}_p(F_{\text{3mer}} R_{\text{3mer}}^T)$). `tt-abiogenesis` verifies both:
1. **Exact Graph-Theoretic Percolation:** Runs the **Hordijk-Steel Maximal RAF Set Algorithm** to iteratively prune reactions lacking food-generated reactants or food-generated catalysts until fixed-point closure.
2. **Nonlinear Mass-Action / Logistic Autocatalytic ODEs:** Integrates coupled polymer concentrations on Grayskull using HiFi4 flux $J = K \cdot C$ and our **cancellation-free BF16 RISC-V Kernel #3**:
   $$C(t+\Delta t) = \operatorname{ReLU}\!\Big(C(t) + \Delta t \cdot \big(\Phi + (J - \delta_{\text{eff}}) \odot C(t)\big)\Big), \qquad \delta_{\text{eff}} = \delta_0 + \gamma \sum_{k=1}^N C_k(t)$$

### Module 4: `Kmer-Homology` — Dual-Card All-vs-All Spectral Homology & Smith-Waterman
Each sequence is mapped to its L2-normalized 3-mer ($64\text{-D} = 2\text{ tiles}$) or 4-mer ($256\text{-D} = 8\text{ tiles}$) frequency vector $\hat{\mathbf{x}}_i$. All $\binom{N}{2}$ pairwise cosine similarities are computed in parallel across both Grayskull ASICs via row-sharded HiFi4 matmul $S = \hat{X} \hat{X}^T$ fused directly into **RISC-V Kernel #4** ($H_{ij} = (\operatorname{ReLU}(S_{ij} - \tau))^2$). Only the sparse filtered tensor $H$ crosses PCIe D2H (cutting PCIe readback traffic by **50%**); exact similarities $S_{ij} = \tau + \sqrt{H_{ij}}$ are reconstructed for top-$K$ hits and verified with **exact Smith-Waterman local alignment** (`match=+2, mismatch=-1, gap=-2`) plus ancestral motif scanning (hammerhead core `CUGAUGA`, proto-tRNA T-loop `GUUCGAA`, poly-purine `GAGAGAAG`).

### Module 5: `WetDry-Sim` — Prebiotic Hydrothermal Wet-Dry Cycling Evolution
Models Darwinian prebiotic selection across alternating **Wet phases (308.15 K)**—where folded stem-loop oligomers resist hydrolytic cleavage while unfolded strands truncate—and **Dry phases (353.15 K)**—where dehydration condensation ligates oligomer fragments under point copying mutation. Every cycle dispatches the entire population's Boltzmann folding evaluation across all **196 Grayskull Tensix cores**.

### Module 6: `Neutral-Net` — Schuster et al. (1994) RNA Neutral-Network Explorer
For any focal proto-ribozyme sequence $s$ of length $L$, `Neutral-Net` constructs its 1-point mutant neighborhood $\mathcal{N}_1(s)$, folds the entire neighborhood concurrently across **Dual Grayskull (196 cores)** via `fold_batch()`, and measures base-pair distance $d_{\text{bp}}(\phi_1, \phi_2) = |\mathcal{P}(\phi_1) \triangle \mathcal{P}(\phi_2)|$, mutational robustness $\rho = \Pr[d_{\text{bp}} \le 2]$, and structural evolvability $\epsilon = |\text{unique folds}| / |\mathcal{N}_1(s)|$.

---

## 5. Four Custom Bare-Metal RISC-V Tensix L1 SRAM Kernels

Each kernel consists of three compiled RISC-V programs (`RISCV_0` NoC reader, `TRISC` SFPU/FPU compute core, `RISCV_1` NoC writer) using **contiguous circular buffers (`c_0..c_7`)** with zero intermediate DRAM spills and cached `Program` descriptors for microsecond dispatch:

![Custom RISC-V Tensix L1 SRAM Kernels](diagrams/03_riscv_tensix_l1_kernels.png)

| Kernel | Source Files | CBs | Fused L1 Operation | e150 (108c) Unfused → Fused | e150 Speedup | e75 (88c) Unfused → Fused | e75 Speedup | Silicon-vs-CPU PCC |
|---|---|---|---|---|---|---|---|---|
| **`bp_boltzmann`** | [`kernels/bp_boltzmann_*.cpp`](kernels/bp_boltzmann_compute.cpp) | 4 | $\exp(C \cdot \beta) \odot M$ | 130.6 µs → **44.7 µs** | **2.92×** | 85.7 µs → **52.7 µs** | **1.62×** | **1.000000** |
| **`quasispecies_step`** | [`kernels/quasispecies_step_*.cpp`](kernels/quasispecies_step_compute.cpp) | 6 | $\operatorname{ReLU}(QX \cdot \bar{f}^{-1} - d X)$ | 104.6 µs → **44.9 µs** | **2.33×** | 110.1 µs → **52.8 µs** | **2.09×** | **0.999981** |
| **`autocat_rk_step`** | [`kernels/autocat_rk_*.cpp`](kernels/autocat_rk_compute.cpp) | 8 | $\operatorname{ReLU}(C + \Delta t(\Phi + (J - \delta)C))$ | 168.1 µs → **51.3 µs** | **3.28×** | 178.4 µs → **61.8 µs** | **2.89×** | **0.999988** |
| **`homology_filter`** | [`kernels/homology_filter_*.cpp`](kernels/homology_filter_compute.cpp) | 3 | $(\operatorname{ReLU}(S - \tau))^2$ | 79.5 µs → **38.2 µs** | **2.08×** | 83.8 µs → **43.4 µs** | **1.93×** | **0.999969** |

*(All microbenchmarks measured on `512 × 512` = 256 BF16 tiles averaged over 25 warm iterations from [`data/kernel_benchmarks.json`](data/kernel_benchmarks.json).)*

---

## 6. Empirical Hardware Benchmarks & Scientific Results

All figures below are rendered strictly from live measured hardware outputs in [`data/`](data/).

### 6.1 Custom RISC-V L1 Kernel Fusion Speedups & Numerical Parity
![RISC-V Kernel Fusion Speedup](plots/01_riscv_kernel_fusion_speedup.png)

### 6.2 Dual-Grayskull 196-Core All-vs-All 4-mer (256-D) Homology Scaling
Measured across pool sizes $N \in \{256, 512, 1024, 2048, 4096\}$ (up to **8.39 Million sequence pairs**, **8.59 GFLOPs** per pass) from [`data/homology_scaling.csv`](data/homology_scaling.csv):

| Pool Size $N$ | Pairs Evaluated | CPU FP32 (AVX2) | Card 0 e150 (108c) Comp / E2E | Card 1 e75 (88c) Comp / E2E | **Dual 196c (58/42) Comp / E2E** | **Peak Silicon Throughput** | **Speedup vs CPU (Comp / E2E)** |
|---|---|---|---|---|---|---|---|
| **256** | 32,640 | 9.70 ms (3.4 Mp/s) | 0.85 ms / 2.47 ms | 1.26 ms / 3.15 ms | 1.39 ms / 3.20 ms | 38.5 Mpairs/s (e150) | 11.4× / 3.92× |
| **512** | 130,816 | 43.69 ms (3.0 Mp/s) | 3.21 ms / 8.44 ms | 3.35 ms / 8.67 ms | **2.76 ms / 7.45 ms** | **47.4 Mpairs/s** | **15.8× / 5.86×** |
| **1,024** | 523,776 | 164.18 ms (3.2 Mp/s) | 9.62 ms / 29.32 ms | 11.24 ms / 31.61 ms | **7.50 ms / 25.03 ms** | **69.8 Mpairs/s** | **21.8× / 6.56×** |
| **2,048** | 2,096,128 | 661.40 ms (3.2 Mp/s) | 35.34 ms / 112.10 ms | 41.09 ms / 119.90 ms | **32.13 ms / 101.52 ms** | **65.2 Mpairs/s** | **20.6× / 6.52×** |
| **4,096** | 8,386,560 | 2,653.23 ms (3.2 Mp/s) | 144.47 ms / 468.25 ms | 167.89 ms / 500.34 ms | **135.52 ms / 468.65 ms** | **61.9 Mpairs/s** | **19.6× / 5.66×** |

![Dual Grayskull Homology Scaling](plots/02_dual_grayskull_homology_scaling.png)

### 6.3 Eigen Quasispecies Error Catastrophe ($N=256$, $L=48$ nt, $\sigma=10$)
Executed across 21 mutation rates concurrently on Dual Grayskull (`12` points on e150, `9` points on e75; Silicon-vs-CPU PCC = **0.999999**, [`data/quasispecies_sweep.json`](data/quasispecies_sweep.json)):
- **Analytical Eigen Threshold:** $\mu_{\text{crit}} = \frac{\ln(10)}{48} = \mathbf{0.0480}$
- **Empirical Silicon Collapse:** $\mu_{\text{emp}} = \mathbf{0.0420}$ (master fraction drops from $1.000 \to 0.025$ while Shannon diversity saturates at $\log_2(256) = 8.0$ bits!)

![Eigen Error Catastrophe](plots/03_eigen_error_catastrophe.png)

### 6.4 Kauffman / Hordijk-Steel RAF vs CAF Percolation & Vaidya (2012) Cooperative Race
- **Hordijk-Steel Percolation Sweep (`N=128`, 13 densities across Dual 196c in `595.4 ms`, [`data/kauffman_raf_sweep.csv`](data/kauffman_raf_sweep.csv)):** Sharp percolation transition at $p = 0.10$ (`maxRAF: 10 → 64`, climbing to `85` at $p=0.24$) with a clearly quantified **autocatalytic bootstrap gap** (`RAF=64` vs `CAF=42` at $p=0.10$, proving 22 reactions strictly require cyclic cross-catalytic bootstrapping!).
- **Vaidya et al. (2012) Cooperative Cross-Catalytic vs. Selfish Race ([`data/coop_vs_selfish.json`](data/coop_vs_selfish.json)):** Executed directly on Grayskull RISC-V Kernel #3 (`PCC = 0.999951` vs CPU FP32); the cooperative hypercycle surges to biomass **`18.12`** while isolated selfish loops drop to **`0.09`** (**`201.74×` Cooperative Dominance Advantage**!).
- **Schuster et al. (1994) Neutral-Network Explorer ([`data/neutral_network.json`](data/neutral_network.json)):** Folding `120` 1-point mutants of a double-stem GNRA proto-ribozyme (`MFE = -59.12 kcal/mol`, `p_MFE = 1.000`) completes in **`23.6 ms`** across 196 cores (`70/51` card split), measuring **59.2% mutational robustness ($\rho$)** and **41.7% structural evolvability ($\epsilon$, 50 unique folds)**!

![Kauffman RAF vs CAF Percolation](plots/04_kauffman_raf_percolation.png)

![Vaidya Coop Race and Schuster Neutral-Net](plots/06_vaidya_coop_and_neutral_net.png)

### 6.5 Hot-Spring Wet-Dry Protocell Evolution & Turner 2004 Thermal Folding
- **BP-Fold Turner 2004 + McCaskill PF (`128 RNA × 3 temps` on Dual 196c):** Authentic experimental $\Delta H^\circ - T\Delta S^\circ$ thermal melting across prebiotic regimes: **−81.46 kcal/mol** (278 K cold prebiotic) → **−68.72 kcal/mol** (298 K ambient) → **−34.49 kcal/mol** (353 K hydrothermal vent) in `58.2 ms` warm steady-state!
- **Wet-Dry Protocell Evolution (`pop=64, 32 cycles` on Dual 196c, [`data/wetdry_evolution.json`](data/wetdry_evolution.json)):** Duplex $T_m$ product-inhibition melting naturally regulates GC content to a Goldilocks **`54.5%`** (preventing hyper-GC duplex deadlock!), while templated cooperative ligation elongates strands from **`36.0 → 45.2 nt`** with `64/64` folded ribozyme candidates (best multi-stem oligomer MFE = **`−67.39 kcal/mol`**).

![Wet-Dry Evolution and Thermal Folding](plots/05_wetdry_and_thermal_folding.png)

### 6.6 Monte-Carlo Randomized Ensembles & Per-Experiment Evolutionary Search (v2.1)
Every experiment in `tt-abiogenesis` now supports **reproducible or OS-entropy randomization** (`--seed <S>`, `--randomize`), an **experiment-specific Evolutionary Search** (`--evolve-search` or `evo-search`), and a **Dual-Grayskull Monte-Carlo Ensemble Simulator** (`monte-carlo`) reporting Mean ± 95% CI, StdDev, P5/Median/P95 quantiles, 10-bin sample histograms, and phase-transition probabilities:

- **Dual-Grayskull Monte-Carlo `BP-Fold` (`32` randomized worlds = 512 RNA strands folded in one 58/42 batched pass, [`data/mc_fold.json`](data/mc_fold.json)):** `Mean = -51.59 ± 0.47 kcal/mol` (`95% CI [-52.05, -51.12]`, `P5 = -53.40`, `P95 = -49.70`, `Pr[MFE < -45 kcal/mol] = 100.0%`) in **`1.52 s`** across all 196 cores (`297/215` card split).
- **Dual-Grayskull Monte-Carlo `Kauffman-RAF` (`32` randomized graphs at critical $p=0.10$, [`data/mc_raf.json`](data/mc_raf.json)):** `Mean = 25.5 ± 5.2 reactions` (`95% CI [20.3, 30.7]`, `min=5`, `median=21`, `max=56`, `Pr[RAF > 0] = 100.0%`) in **`580.1 ms`**.
- **Dual-Grayskull `(1+16)-ES` Evolutionary Folding Search (`30` generations, [`data/evo_fold.json`](data/evo_fold.json)):** Mutates and evaluates 16 candidate RNA offspring concurrently across 196 cores per generation, optimizing folding stability (`-MFE`) from **`37.38 → 67.09 kcal/mol` (`+29.71 kcal/mol` gain, `81%` base-paired)** in **`1.51 s`**.
- **Kauffman-RAF Topology Evolutionary Search (`p=0.06` sub-critical regime, [`data/evo_raf.json`](data/evo_raf.json)):** Rewires catalytic edges via evolutionary search to grow maximal RAF closure from **`29 → 56` reactions** (`CAF=5`, `irrRAF=1`, a **51-reaction cyclic bootstrap gap**!).

![Monte-Carlo Ensembles and Evolutionary Search](plots/07_monte_carlo_and_evo_search.png)

### 6.7 Dual-Grayskull DNA Throughput at Hardware Saturation (`dna-saturation`)
Driving both physical Grayskull ASICs with pipelined back-to-back Dual-CQ waves (`8` sustained iterations, zero host sync bubbles, `L=64 nt` DNA pools up to $N=4096$, [`data/dna_saturation.json`](data/dna_saturation.json)):

| Device / Saturated DNA Workload | Cores | DNA Throughput | Base-Pair Rate | Compute | Peak Load Telemetry | Speedup vs CPU |
|---|---|---|---|---|---|---|
| **Host CPU FP32 (AVX2)** — 4-mer Homology | 1c | `6.08 Mpairs/s` | `0.39 Gbp/s` | `6.2 GFLOPS` | — | `1.0×` |
| **Card 0: Grayskull e150** — 4-mer + L1 Filter | 108c | **`2,204.6 Mpairs/s`** | `141.10 Gbp/s` | `2.26 TFLOPS` | `45W, 30.2°C, 1202 MHz` | **`362.7×`** |
| **Card 1: Grayskull e75** — 4-mer + L1 Filter | 88c | **`1,906.2 Mpairs/s`** | `122.00 Gbp/s` | `1.95 TFLOPS` | `27W, 38.8°C, 1000 MHz` | **`313.6×`** |
| **Dual Grayskull 196c (58/42)** — 4-mer + L1 Filter | **196c** | **`3,827.9 Mpairs/s`** | **`244.99 Gbp/s`** | **`3.92 TFLOPS`** | `72W, ≤39.2°C, AER=0` (`86.4%` scaling eff.) | **`629.7×`** |
| **Dual Grayskull 196c (58/42)** — 1-Hot DNA Hamming | **196c** | **`8,597.3 Mpairs/s`** | **`550.23 Gbp/s`** | **`8.81 TFLOPS`** | `72W` (**`119.4 Mpairs/s/W`**) | — |
| **Dual Grayskull 196c (58/42)** — DNA BP-Fold Boltzmann | **196c** | **`45.54 kStrands/s`** | `2.91 Mbp/s` | `17.9 GFLOPS` | Depth-4 pipelined waves + L1 Kernel #1 | — |

![Dual Grayskull DNA Silicon Saturation](plots/08_dna_silicon_saturation.png)

> **Deep-Dive & Burn-In Audit:** See [`docs/DNA_THROUGHPUT_EXPLAINED.md`](docs/DNA_THROUGHPUT_EXPLAINED.md) for a plain-English explanation of `Mpairs/s` vs `Gbp/s` vs `TFLOPS`, first-principles LPDDR4 bandwidth verification, and a 10-tick live Dual-Grayskull burn-in audit ([`data/dna_burnin_audit.json`](data/dna_burnin_audit.json)).

---

## 7. Interactive Ratatui Rust TUI Workbench (`tt-abio-tui`)

`tt-abiogenesis` v2.2 ships a compiled, zero-subprocess-overhead **Ratatui (`0.30.2`) + Crossterm (`0.29`)** terminal research dashboard linked directly to `lib/libtt_abio_capi.so` (CPU) or `lib/libtt_abio_capi_tt.so` (**Live Dual Tenstorrent Grayskull 196-core silicon**)!

### Features & Interactive Controls
- **Built-In Plain-English Guide on Every Tab:** Each of the 8 tabs opens with a live **"Plain-English Guide: What This Tab Is Doing"** banner explaining the origin-of-life experiment and what the metrics mean without jargon (press `h` or `?` anytime to hide/show it for extra chart height).
- **Live Streaming DNA Burn-In Mode (`c` on Tab 8):** Holds both Grayskull cards at sustained DNA saturation using DRAM-resident zero-upload ticks, rendering live rolling **Throughput (`Mpairs/s`)**, **Silicon Power (`W`)**, and **Peak Die Temp (`°C`)** sparklines alongside a live telemetry log (auto-pauses cleanly on tab switch).
- **Real-World FASTA Import (`--fasta <path>` + `f` toggle):** Load any DNA/RNA FASTA file directly into **Tabs 2 (Fold/NN), 5 (Homology), and 8 (DNA Saturation & Burn-In)**; press **`f`** anytime to toggle between your imported FASTA and synthetic prebiotic pools.
- **One-Key Active Tab Snapshot Export (`x`):** Exports the currently displayed tab's live data as both timestamped **`.json`** and **`.csv`** snapshots into `data/snapshots/` (or `--export-dir <dir>`).
- **One-Key Randomization, Evolutionary Search & Monte-Carlo:** Press **`s`** to toggle reproducible fixed seeds vs. fresh OS-entropy random seeds; press **`e`** on any experiment tab to launch Evolutionary Search; press **`m`** to cycle all 7 Monte-Carlo/Evo targets on Tab 7; press **`l`** to cycle 64/96/128 nt DNA length!
- **Zero-Restart Hardware Switching:** Press `0` (CPU FP32), `1` (Card 0 e150 108c), `2` (Card 1 e75 88c), or `3` (Dual 196c 58/42) on the fly!

### Plain-English Guide: What Each of the 8 TUI Tabs Is Doing

| Tab | Hotkey | What It's Doing (In Plain English) |
|---|---|---|
| **`[1] Overview & Silicon`** | `F1` | **Mission Control:** Watches both Tenstorrent AI cards (196 mini-processors) live — temperature, power, clock speed, and hardware error counters — and benchmarks our 4 custom bare-metal math shortcuts against standard chip ops. |
| **`[2] BP-Fold & Neutral-Net`** | `F2` | **How RNA Folds & Survives Typos:** Like molecular origami, RNA folds onto itself into loops — **MFE** tells you how tightly folded it is (more negative = stronger). Below, we inject 80 single-letter typos across both cards to test **Robustness** (keeping its shape despite typos) vs. **Evolvability** (discovering brand-new shapes). Press `t` for water temperature, `d` for DNA/RNA, or `e` to evolve a super-stable fold. |
| **`[3] Eigen Quasispecies`** | `F3` | **The Copying-Error Cliff:** Early life copied molecules sloppily without modern repair enzymes. This sweeps the per-letter mistake rate ($\mu$): below the tipping point the winning "master" strand survives, but past the cliff genetic information dissolves into random noise. Press `e` to evolve a more error-resilient fitness landscape. |
| **`[4] Kauffman RAF & Vaidya`** | `F4` | **Teamwork vs. Selfishness in the Primordial Soup:** The left chart tests how dense chemical "helper links" must get before molecules spontaneously form a self-sustaining cycle (green bars jump at the percolation tipping point). The right panel pits a cooperative helper-chain ($A \to B \to C \to A$) against lone selfish copiers competing for shared food — teamwork wins overwhelmingly. Press `e` to evolve catalytic wiring. |
| **`[5] 4-mer Homology`** | `F5` | **Molecular Family Tree & Ancient Signatures:** Compares every DNA/RNA strand in the pool against every other strand simultaneously across all 196 Tenstorrent cores (split 58%/42% between cards) to find hidden relatives, verifies top matches letter-by-letter, and hunts for ancient catalytic ribozyme motifs. Press `e` for convergent motif search. |
| **`[6] Wet-Dry Protocells`** | `F6` | **Volcanic Hot-Spring Evolution:** Simulates early-Earth tidal hot springs cycling between warm water (fragile unfolded strands break apart) and hot dry films (strands glue together into longer chains inside tiny lipid bubbles called *protocells*). Press `e` to run a hyperparameter evolutionary search over hot-spring physics! |
| **`[7] MC/Evo`** | `F7` | **Monte-Carlo & Evolutionary Search Lab:** Runs dozens of independently randomized origin-of-life worlds to measure exact averages, 95% confidence intervals, quantiles, 10-bin distributions, and phase-transition probabilities — paired side-by-side with live Evolutionary Search optimization trajectories & best evolved RNA folds. Press `m` to cycle all 7 experiments, `r` to re-run, `s` for fresh random seeds! |
| **`[8] DNA Sat`** | `F8` | **DNA Throughput at Silicon Saturation:** Pushes both Tenstorrent Grayskull AI cards (`108 + 88 = 196` Tensix cores) to full throttle on DNA strands — showing live saturation ramp (`N=256..4096`), CPU vs e150 vs e75 vs Dual 196c comparison (`Mpairs/s` & speedup), Dual-card scaling efficiency, `Gbp-pairs/sec`, `TFLOPS`, and Watts (`Mpairs/s/W`). Press `r` for a full saturation burst or `l` to cycle DNA strand length (`64/96/128 nt`). |

### Launch & Headless CI Render Verification
```bash
# Build & launch Portable CPU Ratatui TUI
make tui && ./bin/tt-abio-tui

# Build & launch Live Dual-Grayskull 196-Core Ratatui TUI (recommended wrapper sets ARCH_NAME & TT_METAL_HOME)
./run_tui_tt.sh
./run_tui_tt.sh --fasta data/hydrothermal_dna_512.fasta --export-dir data/snapshots

# Or invoke directly:
make tui-tt && ARCH_NAME=grayskull TT_METAL_HOME=/path/to/tt-metal \
  ./bin/tt-abio-tui-tt --fasta data/hydrothermal_dna_512.fasta --export-dir data/snapshots

# Headless 8-tab + Burn-In render verification via Ratatui TestBackend (140x40)
./bin/tt-abio-tui --cpu-only --check-render --dump-preview
ARCH_NAME=grayskull TT_METAL_HOME=/path/to/tt-metal ./bin/tt-abio-tui-tt --check-render
```

---

## 8. Adversarial Bug Hunt & Enhancement Sweep Report

Following initial implementation, `tt-abiogenesis` underwent a dedicated **Adversarial Bug Hunt** (ASan + UBSan fuzzing, degenerate inputs, NaN/Inf probes, and live Dual-Grayskull silicon audits) and a 4-stage **Hardware Enhancement Sweep**.

![Adversarial Bug Hunt & Enhancement Loop](diagrams/05_verification_adversarial_loop.png)

### 7.1 Real Bugs Discovered & Fixed

| ID | Severity | Discovery Method | Root Cause | Resolution & Verified Outcome |
|---|---|---|---|---|
| **BUG-01** | **Critical (Silicon)** | Live Dual-Grayskull Parity Audit (`PCC = -0.9911`) | **BF16 Catastrophic Sub-ULP Cancellation** in RISC-V Kernel #3: computing `(1 - dt * eff_decay) * C + dt * (Phi + J * C)` quantized `1 - 0.00412` on BF16's `1/256` ULP grid around `1.0`, causing net biomass drift to invert sign! | Rewrote `kernels/autocat_rk_compute.cpp` to cancellation-free form: `J_net = J - eff_decay`, `Rate = Phi + J_net * C`, `C_next = ReLU(C + dt * Rate)` (reusing `CB3` ring buffer). **Silicon-vs-CPU PCC jumped from `-0.9911` to `+0.998153`!** |
| **BUG-02** | **High (Concurrency)** | Architectural audit of `tt-metal v0.55.0` | Spawning `std::async` host threads calling `ttnn::matmul` / `upload_tile_f32` concurrently risks thread-local allocator races in `tt-metal v0.55.0`. | Refactored all dual-card paths to **single-host-thread non-blocking Dual-CQ overlap** (enqueue Card 1 e75 first, immediately enqueue Card 0 e150). 100% deterministic, zero races, 196-core overlap. |
| **BUG-03** | **High (Numerical)** | Adversarial NaN/Inf Fuzzing (`tests/test_suite.cpp`) | `std::max(NaN, 1.0)` and `std::clamp(NaN, ...)` return `NaN` in C++, allowing `NaN` temperatures, mutation rates, or densities to poison BF16 tensors and RISC-V SFPU tiles. | Added explicit `!std::isfinite()` guards across `safe_boltzmann_beta()`, `fold_sequence_cpu()`, `build_quasispecies_transition_matrix()`, `run_autocatalytic_sim*()`, `run_wet_dry_evolution*()`, and CLI `get_f64()`. |
| **BUG-04** | **Medium (Correctness)** | Mixed-length FASTA adversarial test | In `Eigen-QS`, computing $D_H = L - S S^T$ for mixed-length clouds yielded non-zero self-distance $(D_H)_{ii} = L - L_i$ for sequences shorter than $L$. | Enforced exact diagonal zeroing `(D_H)_{ii} = 0.0f` on both CPU and Silicon paths. |
| **BUG-05** | **Medium (CLI Safety)** | Adversarial CLI negative-arg test (`--count -5`) | `std::stoul("-5")` silently wrapped to `4294967291`, risking OOM allocation. | Replaced `std::stoul` with bounds-checked `std::stoll` rejecting negative or out-of-range uint32 arguments cleanly. |
| **BUG-06** | **High (Silicon ODE)** | Live Dual-Grayskull Vaidya Coop-Race Audit (`PCC = -0.108`) | Initial linear dilution (`eff_decay = d0 + γ ΣC`) placed trace kinetics on a sub-ULP fixed point (`dC ≈ 2.5e-6 << BF16 ULP`), while boosting $K$ without quadratic dilution caused second-order $c^2$ finite-time blowup! | Upgraded competitive exclusion dilution to quadratic carrying capacity (`eff_decay = d0 + γ (ΣC)^2`, scaling $O(C^3)$ vs $O(C^2)$ production), yielding a globally bounded sigmoid with **`201.7×` cooperative dominance** and **Silicon-vs-CPU PCC = `0.999951`**! |

### 7.2 Hardware Enhancement Sweep (Measured Before → After)

1. **Enhancement #1 — Depth-4 Pipelined CQ Waves + Persistent Per-Card Hairpin Mask Cache (`BP-Fold`):** Eliminated per-sequence sync stalls and redundant `M_hairpin` PCIe uploads across temperature sweeps; steady-state folding hit **22.8 ms for 128 RNA sequences (5,600 seq/s)** across 196 cores.
2. **Enhancement #2 — Dual-Card Concurrent Kauffman RAF Density Sweep:** Upgraded Module 3 from single-card sequential runs to lockstep Dual-Card 58%/42% density sweeping (`594.5 ms` for all 13 densities across 196 cores).
3. **Enhancement #3 — Full Dual-Grayskull Acceleration of Module 5 (`WetDry-Sim`):** Wired every evolutionary cycle's thermodynamic folding fitness evaluation directly into Dual-Card `fold_batch()`, putting **all 5 research modules** on live 196-core silicon.
4. **Enhancement #4 — Single-Buffer Filtered PCIe D2H Readback (`Kmer-Homology`):** Kept raw $N \times N$ cosine matrix `d_S` strictly on-device, reading back **only** RISC-V Kernel #4's filtered output `d_F = (ReLU(S - tau))^2` and reconstructing exact $S_{ij} = \tau + \sqrt{F_{ij}}$ for hits. Halved PCIe D2H transfer and host untiling:
   - **$N=2048$ end-to-end:** `173.35 ms → 101.52 ms` (**1.71× faster**!)
   - **$N=4096$ end-to-end:** `763.08 ms → 468.64 ms` (**1.63× faster**!)
   - **Peak silicon compute:** **69.8 Mpairs/s** (**21.8× faster than CPU**) at $N=1024$!

---

## 9. Build, Verification & CLI Reference

### Prerequisites
- **Portable CPU Build:** Linux + `g++` (C++20) — zero external dependencies.
- **Dual-Grayskull Hardware Build:** Tenstorrent `tt-metal v0.55.0`, `/usr/bin/clang++-17` with LLVM `libc++`, and `/dev/tenstorrent/{0,1}`.

### Build & Test Commands
```bash
# 1. Portable standalone CPU build
make cpu

# 2. Run 60-test ASan + UBSan adversarial fuzzing suite + CPU biophysical audit + Rust tests
make test

# 3. Dual Tenstorrent Grayskull hardware build (C++20 + 12 RISC-V Tensix kernels)
make tt

# 4. Run live 196-core Dual-Grayskull Silicon-vs-CPU parity audit + 8-tab TUI render verification
make test-tt

# 5. Run complete 6-part empirical research & scaling suite (writes data/)
ARCH_NAME=grayskull TT_METAL_HOME=/path/to/tt-metal ./bin/tt-abiogenesis-tt bench-suite --out-dir data
```

### CLI Commands
```bash
# Inspect live Tenstorrent card telemetry (temp, power, AICLK, voltage, current, PCIe AER)
./bin/tt-abiogenesis hw-info

# Synthesize a prebiotic RNA/DNA FASTA pool
./bin/tt-abiogenesis gen-fasta --out data/pool.fasta --count 512 --len 64 --pool mixed --kind rna

# Module 1: Secondary structure folding & Boltzmann partition maps (dual|card0|card1|cpu)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt fold --fasta data/pool.fasta --temp 298.15 --mode dual

# Module 2: Eigen Quasispecies Error Catastrophe sweep
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt quasispecies --genotypes 256 --len 48 --sigma 10 --gens 75 --mode dual --json data/qs.json

# Module 3: Kauffman RAF percolation & autocatalytic ODE
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt autocat --species 128 --density 0.12 --steps 100 --mode dual --json data/raf.json

# Module 4: Dual-card all-vs-all 4-mer homology + Smith-Waterman alignment + motif scan
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt homology --count 1024 --len 64 --k 4 --tau 0.45 --mode dual

# Module 5: Hydrothermal Wet-Dry Thermal Cycling Evolution on 196 Tensix cores (supports --seed, --randomize, --evolve-search)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt wetdry --pop 64 --len 36 --cycles 32 --randomize --mode dual --json data/wd.json

# Module 6: Schuster (1994) RNA Neutral-Network 1-Mutant Explorer (supports --seed, --randomize, --evolve-search)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt neutral-net --max-mutants 120 --mode dual --json data/nn.json

# Module 3C: Vaidya (2012) Cooperative vs Selfish RNA Race (supports --seed, --randomize, --noise)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt coop-race --species 128 --noise 0.05 --randomize --mode dual

# Standalone Evolutionary Search across any experiment (fold|quasispecies|raf|homology|wetdry|neutral)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt evo-search --target fold --gens 30 --seed 2026 --mode dual --json data/evo_fold.json

# Standalone Monte-Carlo Randomized Ensemble across any experiment (fold|quasispecies|raf|coop|homology|wetdry|neutral)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt monte-carlo --target fold --trials 32 --seed 2026 --mode dual --json data/mc_fold.json

# Module 8: Dual-Grayskull DNA Throughput at Silicon Saturation (4-mer Homology, BP-Fold & 1-Hot Hamming)
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt dna-saturation --len 64 --iters 8 --mode dual --json data/dna_saturation.json

# Microbenchmark all 4 custom bare-metal RISC-V Tensix L1 kernels on both cards
ARCH_NAME=grayskull TT_METAL_HOME=... ./bin/tt-abiogenesis-tt bench-kernels --rows 512 --cols 512 --json data/kb.json
```

---

## 10. Repository Layout

```text
tt-abiogenesis/
├── assets/
│   └── logo.png                    # Dark-mode widescreen repository hero logo
├── docs/
│   ├── LITERATURE_SYNTHESIS.md     # 10-paper peer-reviewed synthesis & mathematical derivations
│   └── DNA_THROUGHPUT_EXPLAINED.md # Plain-English DNA saturation math, physics proof & 10-tick Burn-In audit
├── include/
│   ├── abio_types.hpp              # Turner 2004 6x6 dH/dS tables, GNRA/Tm, tile types, PCC/RMSE
│   ├── seq_codec.hpp               # Fuzz-hardened DNA/RNA FASTA codec, prebiotic pools, tile encoders
│   ├── abio_engines.hpp            # Portable CPU engines (6 modules + McCaskill PF + Hordijk CAF/irrRAF)
│   ├── tt_telemetry.hpp            # Lock-free /sys/class/tenstorrent HWMON & PCIe AER telemetry
│   ├── tt_abio_backend.hpp         # Dual-Grayskull 196-core backend, cached RISC-V programs, dual-CQ
│   └── tt_abio_capi.h              # Stable C99 FFI header for Rust Ratatui TUI & external bindings
├── kernels/                        # 12 bare-metal RISC-V Tensix L1 SRAM kernel sources (4 x R/C/W)
├── src/
│   ├── main.cpp                    # Unified CLI, 8-part bench-suite, and live Silicon parity auditor
│   └── tt_abio_capi.cpp            # C99 FFI implementation (builds CPU & Dual-Grayskull .so)
├── rust/
│   ├── Cargo.toml                  # Rust workspace
│   └── crates/tt-abio-tui/         # Ratatui 0.30.2 + Crossterm 0.29 8-tab interactive TUI + TestBackend CI
├── tests/
│   └── test_suite.cpp              # 60-test ASan/UBSan adversarial fuzzing, evo-search, MC, Burn-In & DNA sat suite
├── scripts/
│   ├── generate_diagrams.py        # Offline renderer for 6 Mermaid (.mmd) & dark-theme PNG diagrams
│   └── generate_plots.py           # Empirical scientific & hardware scaling plot generator (8 PNGs)
├── diagrams/                       # 6 Mermaid sources + 6 high-DPI architecture/dataflow PNGs + README
├── plots/                          # 8 publication-grade empirical hardware & science PNG plots
├── data/                           # Live measured JSON/CSV benchmarks & synthetic FASTA pools
├── Makefile                        # Portable CPU, C-ABI, Ratatui TUI, ASan/UBSan & Dual-Grayskull builds
├── LICENSE                         # MIT License
└── README.md                       # Comprehensive scientific & hardware documentation
```

---

## 11. Reproducing All Datasets, Plots & Diagrams

```bash
# 1. Regenerate live Dual-Grayskull datasets (data/)
ARCH_NAME=grayskull TT_METAL_HOME=/path/to/tt-metal ./bin/tt-abiogenesis-tt bench-suite --out-dir data

# 2. Regenerate all 6 architecture diagrams (diagrams/*.mmd + diagrams/*.png)
python3 scripts/generate_diagrams.py

# 3. Regenerate all 8 empirical scientific & benchmark plots (plots/*.png)
python3 scripts/generate_plots.py
```
