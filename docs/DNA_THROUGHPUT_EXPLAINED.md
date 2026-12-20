# Understanding DNA Throughput at Saturation on Dual Tenstorrent Grayskull

> **Plain-English Guide, Exact Math & Live Hardware Burn-In Audit (`tt-abiogenesis` v2.2)**

When running **Tab `[8] DNA Sat`** or `./bin/tt-abiogenesis-tt dna-saturation`, `tt-abiogenesis` reports DNA throughput in **`Mpairs/s`**, **`Gbp-pairs/s`**, **`kStrands/s`**, and **`TFLOPS`**. This document explains exactly what every unit means, verifies the physical accuracy of the numbers from first principles, and explains the **`~1,000×` gap** between the portable CPU binary (`~8 Mpairs/s`) and the live Dual-Grayskull hardware binary (`~3,533–8,711 Mpairs/s`).

---

## 1. Quick Answer: What Does `8 Mpairs/s` vs `8,600 Mpairs/s` Actually Mean?

| Binary / Backend | Measured Burn-In Rate (`L=64 nt`) | Plain-English Meaning | Equivalent Base Comparisons / sec | Grayskull Cards State |
|---|---|---|---|---|
| **CPU-only** (`target/debug/tt-abio-tui` or `./bin/tt-abio-tui`) | **`~7.98 Mpairs/s`** | **~8 million** DNA strand-pair comparisons per second | `0.51 Gbp/s` (`0.008 TFLOPS`) | **IDLE** (`250 MHz`, `15 W` each) |
| **Dual Grayskull 196c** (`./bin/tt-abio-tui-tt` — 4-mer + L1 Filter) | **`3,533 – 3,828 Mpairs/s`** | **~3.5 – 3.8 BILLION** DNA strand-pair comparisons per second | `226 – 245 Gbp/s` (`3.92 TFLOPS`) | **ACTIVE** (`1202 / 1000 MHz`, `72–73 W`) |
| **Dual Grayskull 196c** (`./bin/tt-abio-tui-tt` — 1-Hot Hamming) | **`8,568 – 8,711 Mpairs/s`** | **~8.6 – 8.7 BILLION** DNA strand-pair comparisons per second | **`548 – 558 Gbp/s`** (`8.93 TFLOPS`) | **ACTIVE** (`1202 / 1000 MHz`, `72–73 W`) |

> **Important Note if You Saw `~8 Mpairs/s` During Burn-In:**  
> Running `cargo run` inside `rust/` builds and runs the **CPU-only debug binary** (`rust/target/debug/tt-abio-tui` linked to `lib/libtt_abio_capi.so`), which runs at **`~7.98 Mpairs/s`** on a single host CPU core while both Tenstorrent cards remain idle at `250 MHz / 15 W`. To run on live Dual Tenstorrent Grayskull silicon, launch **`./run_tui_tt.sh`** (or `./bin/tt-abio-tui-tt` with `ARCH_NAME=grayskull` and `TT_METAL_HOME` set).

---

## 2. Step-by-Step Arithmetic Behind Every Metric

### A. `Mpairs/s` (Million DNA Strand-Pair Comparisons per Second)
Take a batch of $N = 2{,}048$ DNA sequences, each $L = 64$ bases (`A, C, G, T`) long. Comparing **every DNA strand against every other DNA strand** (all-vs-all upper triangle) requires:
$$\text{Pairs}(N) = \frac{N(N - 1)}{2} = \frac{2048 \times 2047}{2} = \mathbf{2{,}096{,}128\text{ unique strand pairs}}$$

On Dual Tenstorrent Grayskull (196 Tensix cores: `e150 108c` taking 58% of rows + `e75 88c` taking 42% of rows), one 1-Hot exact Hamming matrix multiplication $M = S \cdot S^T$ (`[2048 × 256] × [256 × 2048]`) finishes in **`0.2438 ms`** (less than a quarter of a millisecond):
$$\text{Throughput} = \frac{2{,}096{,}128\text{ pairs}}{0.0002438\text{ s}} = \mathbf{8{,}597{,}273{,}000\text{ pairs/s}} = \mathbf{8{,}597.3\text{ Mpairs/s}}$$

### B. `Gbp-pairs/s` (Billion Individual Base-to-Base Comparisons per Second)
Every one of those 8.60 billion strand-pair comparisons evaluates **$L = 64$ aligned nucleotide positions** (`A==A`, `C==C`, `G==G`, `T==T`):
$$8.597 \times 10^9\text{ strand pairs/s} \times 64\text{ bases} = \mathbf{550.23 \times 10^9\text{ base comparisons/s}} = \mathbf{550.23\text{ Gbp-pairs/s}}$$

#### Biological Scale: How Large Is the Human Genome?
The complete telomere-to-telomere human reference genome (**T2T-CHM13**) contains:
- **Haploid (1 copy, 23 chromosomes):** **`~3.06 billion`** base pairs (~**765 MB** at 2 bits/base, or **~3.1 GB** as plain ASCII text `A/C/G/T`)
- **Diploid (full body cell, 46 chromosomes):** **`~6.1 billion`** base pairs (~**1.5 GB** packed)
- **Protein-coding fraction:** Only **~1.5%** (~45 million bases, ~20,000 genes) directly encodes proteins; the remaining ~98.5% consists of regulatory elements, non-coding RNAs, introns, and structural repeats.

| Organism | Haploid Genome Size | Raw 2-Bit Size | Dual-Grayskull Equivalent (`550 Gbp/s` Hamming) |
|---|---|---|---|
| Proto-ribozyme oligomer (`tt-abiogenesis`) | `64` bases | `16 bytes` | `8.60 billion` comparisons / sec |
| *E. coli* bacterium | `4.6 million` bp | `1.1 MB` | `~119,600` genome-equivalents / sec (`8.4 µs` each) |
| Baker's yeast (*S. cerevisiae*) | `12 million` bp | `3.0 MB` | `~45,850` genome-equivalents / sec (`21.8 µs` each) |
| Fruit fly (*Drosophila*) | `140 million` bp | `35 MB` | `~3,930` genome-equivalents / sec (`0.25 ms` each) |
| **Human (T2T-CHM13)** | **`3.06 billion` bp** | **`765 MB`** | **`~180` genome-equivalents / sec (`5.6 ms` each)** |
| Axolotl salamander | `32 billion` bp | `8.0 GB` | `~17.2` genome-equivalents / sec (`58 ms` each) |

**Compared across your hardware modes (for 1 haploid human genome = `3.06 billion` base comparisons):**
- **Dual Grayskull 1-Hot Hamming (`550 Gbp/s` @ `72 W`):** **~5.6 milliseconds** (~**180 human genomes/sec**, **`119.4 Mpairs/s/W`**)
- **Dual Grayskull 4-mer Homology + L1 Filter (`245 Gbp/s`):** **~12.5 milliseconds** (~**80 human genomes/sec**)
- **Host CPU-only (`0.51 Gbp/s`):** **~6.0 seconds** (~**1,070× slower** than Dual Grayskull)
- **Dual Grayskull DNA Boltzmann Folding (`45.5 kStrands/s` = `2.91 Mbp/s`):** **~17.5 minutes** to fold 3.06 billion bases in 64-nt windows (because folding computes an $L \times L$ pairwise interaction matrix per strand)

### C. Why the Three DNA Workloads Have Different Rates
1. **1-Hot Pairwise Hamming (`8,568 – 8,711 Mpairs/s`, `8.8–8.9 TFLOPS`):**  
   Pure `BF16` HiFi4 systolic matrix multiplication $M = S \cdot S^T$ with minimal DRAM writes (`8.39 MB` output split across two cards). Fastest possible DNA comparison kernel.
2. **4-mer Spectral Homology + Fused RISC-V L1 Filter (`3,533 – 3,828 Mpairs/s`, `3.92 TFLOPS`):**  
   Computes all-vs-all 256-D 4-mer (`AAAA..TTTT`) cosine similarities $S = X \cdot X^T$ **and** executes our custom bare-metal RISC-V L1 threshold filter $H = (\operatorname{ReLU}(S - \tau))^2$ (**Kernel #4**). Roughly 2× more DRAM traffic than raw Hamming, still **630× faster than host AVX2 CPU**.
3. **DNA BP-Fold Boltzmann Contact Maps (`45.54 kStrands/s`, `2.91 Mbp/s`):**  
   Per-strand folding is quadratic in length ($L \times L$ hydrogen-bond contact matrix $C = (E W_{\text{bp}}) E^T$ plus elementwise exponential Boltzmann kernel $\exp(C\beta) \odot M_{\text{hairpin}}$ via **Kernel #1**), evaluating **45,540 complete 64-nt DNA strands per second**.

---

## 3. First-Principles Hardware & Physics Verification

Can two Tenstorrent Grayskull cards (e150 + e75) physically sustain `8.8–8.9 TFLOPS` and `8.6 B pairs/s`? Let's cross-check against the silicon specs:

1. **Compute Ceiling Check (HiFi4 BF16 FPU):**
   - Grayskull e150: `108 cores × 1.202 GHz × 512 HiFi4 ops/cycle ≈ 66.5 TFLOPS` theoretical peak.
   - Grayskull e75: `88 cores × 1.000 GHz × 512 HiFi4 ops/cycle ≈ 45.1 TFLOPS` theoretical peak.
   - Combined theoretical HiFi4 peak: **~111.6 TFLOPS**.
   - Measured `8.81 – 8.93 TFLOPS` is **~8% of theoretical systolic peak** — completely consistent with a skinny inner dimension (`K = 256`) that is **LPDDR4 memory-bandwidth bound**, not math-unit bound!
2. **Memory Bandwidth Check (LPDDR4x Interleaved DRAM):**
   - For 1-Hot Hamming (`N = 2048`): inputs (`1.05 MB`) stay resident in 196 MB on-chip L1 SRAM; output (`2048 × 2048 × 2 B = 8.39 MB`) writes `4.86 MB` to Card 0 DRAM and `3.53 MB` to Card 1 DRAM.
   - At `0.244 ms`, Card 0 effective write bandwidth is `4.86 MB / 0.000244 s ≈ 19.9 GB/s` (well inside Grayskull's ~102 GB/s LPDDR4x peak!).
   - For 4-mer Homology + Kernel #4 (`N = 4096`): total DRAM traffic is `3 × 33.55 MB = 100.7 MB` (`~58.4 MB` on Card 0 e150). At `2.19 ms`, Card 0 effective DRAM bandwidth is `58.4 MB / 0.00219 s ≈ 26.7 GB/s` — spot-on for interleaved LPDDR4 on Grayskull!
3. **Numerical Parity Check:**
   - All 4 custom RISC-V L1 kernels and HiFi4 matmul pipelines are continuously audited by `./bin/tt-abiogenesis-tt audit --mode dual`, confirming **Silicon-vs-CPU FP32 Pearson Correlation (PCC) = `0.999969 – 1.000000`** with **zero PCIe AER errors (`AER = 0`)**.

---

## 4. Live 10-Tick Dual-Grayskull Burn-In Audit (`data/dna_burnin_audit.json`)

Executed directly on physical **Card 0 (e150 108c)** + **Card 1 (e75 88c)** at `N = 2048`, `L = 64 nt`, `burst_iters = 6` (`25.15M` DNA pairs per tick across 4-mer + Hamming bursts, `251.54M` pairs total):

| Tick | 4-mer + L1 (`Mpairs/s`) | 1-Hot Hamming (`Mpairs/s`) | Base Rate (`Gbp/s`) | Compute (`TFLOPS`) | e150 Telemetry | e75 Telemetry | Combined Power | Tick Time | AER |
|---|---|---|---|---|---|---|---|---|---|
| **#1** *(cold JIT)* | `12.4` | `8,589.7` | `549.7` | `8.800` | `29.1°C / 43W / 1202 MHz` | `36.6°C / 25W / 1000 MHz` | `68 W` | `1018.4 ms` | `0` |
| **#2** | `3,512.0` | `8,563.4` | `548.1` | `8.773` | `29.1°C / 44W / 1202 MHz` | `36.6°C / 25W / 1000 MHz` | `69 W` | `5.35 ms` | `0` |
| **#3** | `3,523.8` | `8,490.4` | `543.4` | `8.698` | `29.0°C / 44W / 1202 MHz` | `36.6°C / 25W / 1000 MHz` | `69 W` | `5.34 ms` | `0` |
| **#4** | `3,528.8` | `8,448.2` | `540.7` | `8.655` | `29.0°C / 45W / 1202 MHz` | `36.6°C / 26W / 1000 MHz` | `71 W` | `5.34 ms` | `0` |
| **#5** | `3,515.2` | `8,613.8` | `551.3` | `8.825` | `28.9°C / 45W / 1202 MHz` | `36.6°C / 26W / 1000 MHz` | `71 W` | `5.33 ms` | `0` |
| **#6** | `3,529.0` | `8,498.2` | `543.9` | `8.706` | `28.9°C / 46W / 1202 MHz` | `36.6°C / 26W / 1000 MHz` | `72 W` | `5.33 ms` | `0` |
| **#7** | `3,516.6` | `8,673.2` | `555.1` | `8.886` | `28.9°C / 46W / 1202 MHz` | `36.6°C / 26W / 1000 MHz` | `72 W` | `5.32 ms` | `0` |
| **#8** | `3,591.0` | `8,587.2` | `549.6` | `8.798` | `28.9°C / 46W / 1202 MHz` | `36.7°C / 27W / 1000 MHz` | `73 W` | `5.26 ms` | `0` |
| **#9** | `3,557.3` | `8,530.0` | `545.9` | `8.739` | `29.0°C / 46W / 1202 MHz` | `36.7°C / 27W / 1000 MHz` | `73 W` | `5.30 ms` | `0` |
| **#10** | `3,526.9` | **`8,711.3`** | **`557.5`** | **`8.925`** | `29.0°C / 46W / 1202 MHz` | `36.8°C / 27W / 1000 MHz` | `73 W` | `5.30 ms` | `0` |
| **Warm Avg (#2–10)** | **`3,533.4`** | **`8,568.4`** | **`548.4`** | **`8.778`** | `29.0°C / 45.3W / 1202 MHz` | `36.7°C / 26.1W / 1000 MHz` | **`71.4 W`** | **`5.32 ms`** | **`0`** |

- **Steady-state jitter across warm ticks #2–#10:** `< 1.1%`!
- **Speedup over host CPU burn-in (`7.98 Mpairs/s`):** **`443×`** on 4-mer + L1 Filter and **`1,073×`** on 1-Hot Pairwise Hamming!

---

## 5. Honest Distinction: On-Chip Saturation vs. End-to-End Pipeline

- **On-Chip Silicon Saturation (Tab 8 — `3.5 – 8.7 B pairs/s`):** Measures **pure Tenstorrent device throughput** with DNA tiles resident in card LPDDR4/L1 SRAM and zero PCIe readback between waves. This reflects the true computational ceiling of the 196 Tensix cores.
- **Full End-to-End Pipeline (Tab 5 — `20 – 70 Mpairs/s`):** Includes host-to-device PCIe upload, device-to-host PCIe readback of sparse filtered tensors, host untiling, and exact CPU Smith-Waterman dynamic-programming alignment on top matches. This is why offloading thresholding into **bare-metal RISC-V L1 Kernel #4** (`50%` less PCIe readback) and keeping burn-in tensors DRAM-resident unlocks orders-of-magnitude higher effective throughput.

---

## 6. How to Launch Live Dual-Grayskull Burn-In (Not CPU Mode!)

```bash
# Recommended one-command launcher (sets ARCH_NAME & TT_METAL_HOME automatically):
./run_tui_tt.sh

# Or import a real FASTA file directly into Tabs 2, 5, and 8:
./run_tui_tt.sh --fasta data/hydrothermal_dna_512.fasta
```
Inside the TUI:
- Confirm the top header badge reads **`DUAL 196c 58/42`** (green) — **not** `CPU FP32 AVX2` (cyan).
- Press **`F8`** → **`c`** to start continuous Live Burn-In (`BURN-IN: LIVE` red badge), **`r`** for the full `N=256..4096` saturation ramp, and **`x`** to export timestamped `.json` + `.csv` snapshots to `data/snapshots/`.
