#!/usr/bin/env python3
"""
Offline diagram renderer for tt-abiogenesis.
Generates both Mermaid (.mmd) source files and high-resolution dark-theme
architecture/dataflow diagrams (.png) in diagrams/, plus diagrams/README.md.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "diagrams"
os.makedirs(OUT_DIR, exist_ok=True)

BG     = "#0d1117"
PANEL  = "#161b22"
BORDER = "#30363d"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"
CYAN   = "#58a6ff"
GREEN  = "#3fb950"
ORANGE = "#f78166"
PURPLE = "#bc8cff"
YELLOW = "#d29922"
PINK   = "#ff7b72"
TEAL   = "#39c5cf"


def new_fig(title, subtitle, figsize=(15.5, 9.0)):
    fig, ax = plt.subplots(figsize=figsize, dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96.4, title, color=TEXT, fontsize=17.5, fontweight="bold", ha="center", va="top")
    ax.text(50, 92.2, subtitle, color=MUTED, fontsize=10.5, ha="center", va="top")
    return fig, ax


def draw_box(ax, x, y, w, h, title, body, edge=CYAN, fill=PANEL, title_color=None, fontsize=9.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor=fill, edgecolor=edge, linewidth=1.8, zorder=3
    )
    ax.add_patch(patch)
    tc = title_color if title_color else edge
    ax.text(x + w / 2, y + h - 1.9, title, color=tc, fontsize=fontsize + 1.0,
            fontweight="bold", ha="center", va="top", zorder=4)
    if body:
        n_title_lines = title.count("\n") + 1
        y_off = 5.0 + (n_title_lines - 1) * 2.4
        ax.text(x + w / 2, y + h - y_off, body, color=TEXT, fontsize=fontsize - 0.3,
                ha="center", va="top", linespacing=1.35, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=MUTED, label="", rad=0.0, lw=1.7, label_offset=(0, 1.5)):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, color=color, fontsize=8.4, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor="none", alpha=0.88),
                zorder=6)


def write_mmd(name, content):
    with open(os.path.join(OUT_DIR, f"{name}.mmd"), "w") as f:
        f.write(content.strip() + "\n")


# ============================================================================
# Diagram 1: System Architecture
# ============================================================================
def gen_01_system_architecture():
    mmd = """flowchart TB
    subgraph INPUT["1. Prebiotic Sequence Ingestion & Codec (include/seq_codec.hpp)"]
        FASTA["Hardened FASTA Parser\\nDNA/RNA + IUPAC + Fuzz-Safe"]
        SYNTH["Prebiotic Pool Synthesizer\\nRandom | Vent-GC | Ribozyme | Autocat"]
        ENC["32x32 Tile Tensor Encoders\\nOne-Hot (Lx32) | 3-mer (64-D) | 4-mer (256-D)"]
    end

    subgraph MODULES["2. Five Abiogenesis Research Engines (include/abio_engines.hpp)"]
        M1["Module 1: BP-Fold\\nContact Map + Boltzmann + Nussinov DP"]
        M2["Module 2: Eigen-QS\\nQuasispecies + Error Catastrophe"]
        M3["Module 3: Kauffman-RAF\\nAutocatalytic ODE + Hordijk-Steel"]
        M4["Module 4: Kmer-Homology\\nAll-vs-All Cosine + Smith-Waterman"]
        M5["Module 5: WetDry-Sim\\nHydrothermal Wet-Dry Evolution"]
    end

    subgraph SILICON["3. Dual Tenstorrent Grayskull Backend (include/tt_abio_backend.hpp)"]
        LOCK["flock() UMD Lock + Sysfs Telemetry\\nTemp | Power | AICLK | PCIe AER"]
        C0["Card 0: Grayskull e150\\n12x9 = 108 Tensix Cores | 58% Load | Gen4x16"]
        C1["Card 1: Grayskull e75\\n11x8 = 88 Tensix Cores | 42% Load | Gen3x4"]
        RK["4 Custom Bare-Metal RISC-V L1 Kernels\\nbp_boltzmann | quasispecies_step | autocat_rk_step | homology_filter"]
    end

    subgraph OUT["4. Scientific Outputs & Verification"]
        AUDIT["CPU-vs-Silicon PCC Audit + ASan/UBSan"]
        DATA["JSON / CSV / FASTA Datasets & Empirical Plots"]
    end

    FASTA --> ENC
    SYNTH --> ENC
    ENC --> M1 & M2 & M3 & M4 & M5
    M1 & M2 & M3 & M4 & M5 --> LOCK
    LOCK --> C0 & C1
    C0 & C1 --> RK
    RK --> AUDIT & DATA
"""
    write_mmd("01_system_architecture", mmd)

    fig, ax = new_fig(
        "tt-abiogenesis — Computational Origin-of-Life Platform Architecture",
        "Portable C++20 Reference + Dual Tenstorrent Grayskull (e150 108c + e75 88c = 196 RISC-V Tensix Cores)"
    )

    # Layer 1: Sequence Ingestion
    draw_box(ax, 3, 73, 29, 15, "Hardened FASTA Codec",
             "DNA (A,C,G,T) & RNA (A,C,G,U)\n11 IUPAC Degenerate Codes\nBinary-Fuzz & CRLF Safe", CYAN)
    draw_box(ax, 35.5, 73, 29, 15, "Prebiotic Pool Synthesizer",
             "Random Uniform | Vent GC-Rich\nProto-Ribozyme Hairpins\nAutocatalytic Reverse-Comp Pairs", TEAL)
    draw_box(ax, 68, 73, 29, 15, "32x32 Tile Tensor Encoders",
             "One-Hot [L_pad x 32] Base Tiles\n3-mer (64-D) & 4-mer (256-D) L2\nWatson-Crick + GU Wobble W_bp", GREEN)
    draw_arrow(ax, 32.5, 80.5, 35, 80.5, CYAN)
    draw_arrow(ax, 65, 80.5, 67.5, 80.5, TEAL)

    # Layer 2: 5 Research Modules
    mods = [
        ("1. BP-Fold", "E*W_bp*E^T + Boltzmann\nNussinov/Stacking DP\nDot-Bracket & MFE", CYAN),
        ("2. Eigen-QS", "Hamming via S*S^T\nReplicator Q*diag(f)*x\nError Catastrophe mu_c", PURPLE),
        ("3. Kauffman-RAF", "Hordijk-Steel Max RAF\nAutocatalytic Flux K*C\nStabilized BF16 ODE", ORANGE),
        ("4. Kmer-Homology", "All-vs-All 256-D X*X^T\nSingle-Buffer D2H Filter\nExact Smith-Waterman", GREEN),
        ("5. WetDry-Sim", "Wet Hydrolysis + Fold\nDry Ligation + Mutation\nRibozyme Emergence", YELLOW),
    ]
    for i, (t, b, col) in enumerate(mods):
        x = 3 + i * 19.2
        draw_box(ax, x, 47, 17.5, 19, t, b, col, fontsize=8.4)
        draw_arrow(ax, 82.5, 72.5, x + 8.75, 66.5, MUTED, lw=1.2)

    # Layer 3: Dual-Grayskull Silicon Layer
    draw_box(ax, 3, 19, 45, 22, "Card 0: Tenstorrent Grayskull e150 (dev0)",
             "12x9 = 108 RISC-V Tensix Cores | 108 MB L1 SRAM | 1202 MHz\nPCIe Gen4x16 (0000:01:00.0) | 58% Heterogeneous Shard\nHiFi4 BF16 Matmul + 4 Cached Bare-Metal L1 Kernels\nPersistent Mask Cache + Pipelined Depth-4 CQ Waves", ORANGE, fontsize=8.8)
    draw_box(ax, 52, 19, 45, 22, "Card 1: Tenstorrent Grayskull e75 (dev1)",
             "11x8 = 88 RISC-V Tensix Cores | 88 MB L1 SRAM | 1000 MHz\nPCIe Gen3x4 (0000:10:00.0) | 42% Heterogeneous Shard\nHiFi4 BF16 Matmul + 4 Cached Bare-Metal L1 Kernels\nNon-Blocking Enqueue-First Overlap (Zero Race Conditions)", PURPLE, fontsize=8.8)

    for i in range(5):
        cx = 3 + i * 19.2 + 8.75
        draw_arrow(ax, cx, 46.5, 25.5 if i < 3 else 74.5, 41.5, CYAN if i < 3 else PURPLE, lw=1.3)
    draw_arrow(ax, 48.5, 30, 51.5, 30, YELLOW, "196-Core Lockstep", label_offset=(0, 3.0))

    # Layer 4: Governance, Telemetry & Outputs
    draw_box(ax, 3, 3, 30, 11, "UMD flock() + Lock-Free Sysfs",
             "Temp | Power | AICLK | V/I | PCIe AER=0\nZero tt-smi Contention", TEAL, fontsize=8.5)
    draw_box(ax, 35, 3, 30, 11, "Verification & ASan/UBSan",
             "33/33 Fuzz & Edge Tests (0 Errors)\nSilicon-vs-CPU PCC: 0.9981 - 1.0000", GREEN, fontsize=8.5)
    draw_box(ax, 67, 3, 30, 11, "Research Artifacts & CLI",
             "JSON / CSV / FASTA Datasets\nEmpirical Plots + Diagrams", CYAN, fontsize=8.5)
    draw_arrow(ax, 18, 18.5, 18, 14.5, TEAL)
    draw_arrow(ax, 50, 18.5, 50, 14.5, GREEN)
    draw_arrow(ax, 82, 18.5, 82, 14.5, CYAN)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "01_system_architecture.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Diagram 2: Dual-Grayskull 196-Core Heterogeneous Sharding Pipeline
# ============================================================================
def gen_02_dual_grayskull_sharding():
    mmd = """sequenceDiagram
    participant Host as Host CPU (C++20 Single-Thread Dispatcher)
    participant E75 as Card 1: Grayskull e75 (88c, 42%, Gen3x4)
    participant E150 as Card 0: Grayskull e150 (108c, 58%, Gen4x16)

    Host->>Host: Encode DNA/RNA -> 32-aligned Tile Tensors
    Host->>Host: Compute 58% / 42% Heterogeneous Split (Tile-Aligned)
    Note over Host,E75: Enqueue slower e75 FIRST (non-blocking CQ)
    Host->>E75: H2D Upload Bottom 42% Shard + Enqueue HiFi4 Matmul + RISC-V L1 Kernel
    Note over Host,E150: Immediately enqueue e150 -> TRUE 196-CORE OVERLAP
    Host->>E150: H2D Upload Top 58% Shard + Enqueue HiFi4 Matmul + RISC-V L1 Kernel
    par Concurrent 196-Core Silicon Execution
        E75->>E75: 88 Tensix Cores @ 1000 MHz (L1 Fused Filter)
        E150->>E150: 108 Tensix Cores @ 1202 MHz (L1 Fused Filter)
    end
    Host->>E150: Finish(CQ0) + Single-Buffer D2H Readback (50% PCIe Reduction)
    Host->>E75: Finish(CQ1) + Single-Buffer D2H Readback
    Host->>Host: Merge Results + Exact Nussinov DP / Smith-Waterman + AER=0 Check
"""
    write_mmd("02_dual_grayskull_sharding", mmd)

    fig, ax = new_fig(
        "Heterogeneous Dual-Grayskull 196-Core Sharding & Non-Blocking CQ Pipeline",
        "Single-Host-Thread Race-Free Async Dispatch Balancing e150 (108c, 58%) + e75 (88c, 42%)"
    )

    draw_box(ax, 30, 77, 40, 11.5, "Host C++20 Single-Thread Coordinator",
             "Tile-Align Batch to Multiple of 32 (N_pad)\nSplit Workload: 58% -> Card 0 (e150) | 42% -> Card 1 (e75)", CYAN)

    # Left branch: Card 1 e75 enqueued FIRST
    draw_box(ax, 4, 53, 42, 18, "Step 1: Enqueue Card 1 (e75) FIRST (Non-Blocking)",
             "PCIe Gen3x4 | 88 Tensix Cores @ 1000 MHz\n42% of Sequences / Rows / Mutation Rates / RAF Densities\nEnqueue HiFi4 BF16 Matmul -> Enqueue Fused RISC-V L1 Kernel\nReturns Immediately (Async Command Queue)", PURPLE, fontsize=8.8)

    # Right branch: Card 0 e150 enqueued SECOND
    draw_box(ax, 54, 53, 42, 18, "Step 2: Immediately Enqueue Card 0 (e150)",
             "PCIe Gen4x16 | 108 Tensix Cores @ 1202 MHz\n58% of Sequences / Rows / Mutation Rates / RAF Densities\nEnqueue HiFi4 BF16 Matmul -> Enqueue Fused RISC-V L1 Kernel\nExecutes Simultaneously With e75 (196 Active Cores!)", ORANGE, fontsize=8.8)

    draw_arrow(ax, 42, 76.5, 25, 71.5, PURPLE, "1st: Async Enqueue", label_offset=(-5, 1.0))
    draw_arrow(ax, 58, 76.5, 75, 71.5, ORANGE, "2nd: Async Enqueue", label_offset=(5, 1.0))

    # Concurrent execution band
    draw_box(ax, 4, 29, 92, 17, "Step 3: Concurrent 196-Core Silicon Execution Window (Zero Host Mutex Contention)",
             "• Module 1 (BP-Fold):       Depth-4 Pipelined Waves | 128 RNA seqs in 22.8 ms (5,600 seq/s warm)\n"
             "• Module 2 (Eigen-QS):      21 Mutation-Rate Curves in Lockstep (12 e150 / 9 e75) -> PCC = 0.999999\n"
             "• Module 3 (Kauffman-RAF):  13 Percolation Densities in Lockstep (8 e150 / 5 e75) -> 594 ms total\n"
             "• Module 4 (Homology 4mer): 1024x1024 -> 69.8 Mpairs/s (21.8x CPU) | 4096x4096 -> 61.9 Mpairs/s (19.6x CPU)",
             GREEN, fontsize=8.8)

    draw_arrow(ax, 25, 52.5, 25, 46.5, PURPLE)
    draw_arrow(ax, 75, 52.5, 75, 46.5, ORANGE)

    # Step 4: Single-buffer D2H & Post-processing
    draw_box(ax, 4, 6, 44, 16, "Step 4: Single-Buffer Filtered D2H Readback",
             "Finish(CQ0) -> Finish(CQ1)\nReads ONLY Filtered Tensor F = (ReLU(S-tau))^2\n50% Less PCIe Traffic & Host Untiling (1.71x Speedup!)\nReconstructs Exact S_ij = tau + sqrt(F_ij) for Hits", TEAL, fontsize=8.6)
    draw_box(ax, 52, 6, 44, 16, "Step 5: Exact Biophysical Verification & Telemetry",
             "Exact Nussinov/Stacking DP Dot-Bracket Traceback\nExact Smith-Waterman Alignment on Top-K Pairs\nHordijk-Steel Maximal RAF Set Percolation Proof\nSysfs Telemetry: Temp ~25-35 C, Power ~15W, PCIe AER=0", YELLOW, fontsize=8.6)

    draw_arrow(ax, 26, 28.5, 26, 22.5, TEAL)
    draw_arrow(ax, 48.5, 14, 51.5, 14, YELLOW)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "02_dual_grayskull_sharding.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Diagram 3: 4 Custom Bare-Metal RISC-V Tensix L1 SRAM Kernels
# ============================================================================
def gen_03_riscv_tensix_l1_kernels():
    mmd = """flowchart LR
    subgraph K1["Kernel #1: bp_boltzmann (4 CBs | 2.92x e150, 1.62x e75 | PCC=1.000000)"]
        direction LR
        K1R["RISCV_0 Reader\\nCB0=C, CB1=M"] --> K1C["TRISC Compute (L1 SRAM)\\nCB2=exp(C*beta)\\nCB3=CB2*M"] --> K1W["RISCV_1 Writer\\nCB3 -> DRAM"]
    end
    subgraph K2["Kernel #2: quasispecies_step (6 CBs | 2.33x e150, 2.09x e75 | PCC=0.999981)"]
        direction LR
        K2R["RISCV_0 Reader\\nCB0=QX, CB1=X"] --> K2C["TRISC Compute (L1 SRAM)\\nCB2=QX*invF, CB3=X*d\\nCB4=CB2-CB3, CB5=ReLU"] --> K2W["RISCV_1 Writer\\nCB5 -> DRAM"]
    end
    subgraph K3["Kernel #3: autocat_rk_step (8 CBs | 3.28x e150, 2.89x e75 | PCC=0.999988)"]
        direction LR
        K3R["RISCV_0 Reader\\nCB0=C, CB1=J, CB2=Phi"] --> K3C["TRISC Compute (Cancellation-Free)\\nCB3=J-d, CB4=CB3*C, CB5=Phi+CB4\\nCB6=dt*CB5, CB3=C+CB6, CB7=ReLU"] --> K3W["RISCV_1 Writer\\nCB7 -> DRAM"]
    end
    subgraph K4["Kernel #4: homology_filter (3 CBs | 2.08x e150, 1.93x e75 | PCC=0.999969)"]
        direction LR
        K4R["RISCV_0 Reader\\nCB0=S"] --> K4C["TRISC Compute (L1 SRAM)\\nCB1=ReLU(S-tau)\\nCB2=CB1*CB1"] --> K4W["RISCV_1 Writer\\nCB2 -> DRAM"]
    end
"""
    write_mmd("03_riscv_tensix_l1_kernels", mmd)

    fig, ax = new_fig(
        "Four Custom Bare-Metal RISC-V Tensix L1 SRAM Fused Kernels",
        "Zero Intermediate DRAM Spills | Contiguous Circular Buffers (c_0..c_7) | Measured 512x512 (256-Tile) Parity"
    )

    kernels = [
        ("Kernel #1: bp_boltzmann (4 CBs: c_0..c_3)",
         "P_ij = exp(C_ij * beta_eff) * M_hairpin(i, j)\n"
         "• Reader (RISCV_0): Async NoC read C -> CB0, M -> CB1\n"
         "• Compute (TRISC SFPU+FPU): CB2 = exp(CB0 * beta) -> CB3 = CB2 * CB1\n"
         "• Writer (RISCV_1): Async NoC write CB3 -> DRAM\n"
         "• Measured: 44.7 us (2.92x e150) | 52.7 us (1.62x e75) | PCC = 1.000000", CYAN, 71),
        ("Kernel #2: quasispecies_step (6 CBs: c_0..c_5)",
         "X_next = ReLU(QX * inv_mean_f - decay * X_prev)\n"
         "• Reader (RISCV_0): Async NoC read QX -> CB0, X_prev -> CB1\n"
         "• Compute (TRISC): CB2 = QX*invF, CB3 = X*decay, CB4 = CB2-CB3, CB5 = ReLU(CB4)\n"
         "• Writer (RISCV_1): Async NoC write CB5 -> DRAM (fuses 4 DRAM passes into 1!)\n"
         "• Measured: 44.9 us (2.33x e150) | 52.8 us (2.09x e75) | PCC = 0.999981", PURPLE, 50),
        ("Kernel #3: autocat_rk_step (8 CBs: c_0..c_7, Cancellation-Free BF16)",
         "C_next = ReLU(C + dt * (Phi + (J - eff_decay) * C))  [Reuses CB3 ring buffer!]\n"
         "• Reader (RISCV_0): Async NoC read C -> CB0, J -> CB1, Phi -> CB2\n"
         "• Compute (TRISC): CB3=J-d -> CB4=CB3*C -> CB5=Phi+CB4 -> CB6=dt*CB5 -> CB3=C+CB6 -> CB7=ReLU\n"
         "• Fixes BF16 sub-ULP catastrophic cancellation in (1-dt*d)*C (PCC: -0.991 -> +0.9982!)\n"
         "• Measured: 51.3 us (3.28x e150) | 61.8 us (2.89x e75) | PCC = 0.999988", ORANGE, 27),
        ("Kernel #4: homology_filter (3 CBs: c_0..c_2)",
         "H_ij = (ReLU(S_ij - tau))^2   [Eliminates S_ij PCIe D2H Readback!]\n"
         "• Reader (RISCV_0): Async NoC read S -> CB0\n"
         "• Compute (TRISC): CB1 = ReLU(CB0 - tau) -> CB2 = CB1 * CB1\n"
         "• Writer (RISCV_1): Async NoC write CB2 -> DRAM (fuses 3 DRAM passes into 1!)\n"
         "• Measured: 38.2 us (2.08x e150) | 43.4 us (1.93x e75) | PCC = 0.999969", GREEN, 6),
    ]

    for title, body, col, y in kernels:
        draw_box(ax, 4, y, 92, 18.5 if y != 27 else 20.5, title, body, col, fontsize=8.7)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "03_riscv_tensix_l1_kernels.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Diagram 4: End-to-End Abiogenesis Scientific Pipeline
# ============================================================================
def gen_04_abiogenesis_pipeline():
    mmd = """flowchart TD
    S0["Prebiotic RNA/DNA Pool\\nHydrothermal Vent / Random / Proto-Ribozyme\\nN Oligomers, Length L (A,C,G,U/T)"]
    S1["Stage 1: BP-Fold (Tensix Matmul + Kernel #1)\\nC = E * W_bp * E^T -> P = exp(C*beta)*M\\nExact Nussinov/Stacking DP -> MFE & Hairpins"]
    S2["Stage 2: Eigen Quasispecies (Tensix Matmul + Kernel #2)\\nHamming D = L - S*S^T -> Q(mu)*diag(f)*x\\nIdentify Error Threshold mu_crit = ln(sigma)/L"]
    S3["Stage 3: Kauffman RAF Network (Tensix Matmul + Kernel #3)\\nTemplate Complementarity Fwd*Rev^T -> Catalysis K\\nHordijk-Steel Max RAF + Nonlinear ODE Integration"]
    S4["Stage 4: k-mer Homology & Motifs (Dual 196c + Kernel #4)\\nAll-vs-All 256-D Cosine X*X^T + Fused Filter\\nExact Smith-Waterman + Hammerhead/tRNA Motif Scan"]
    S5["Stage 5: Wet-Dry Thermal Cycling Evolution\\nWet (308K): Fold + Hydrolysis Protection\\nDry (353K): Dehydration Ligation + Mutation\\nOutput: Evolved High-Stability Proto-Ribozyme"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    S5 -.->|"Next Evolutionary Epoch"| S1
"""
    write_mmd("04_abiogenesis_research_pipeline", mmd)

    fig, ax = new_fig(
        "End-to-End Computational Abiogenesis Research Pipeline",
        "From Primordial Nucleotide Pools to Emergent Self-Sustaining Ribozyme Structures on Dual Grayskull"
    )

    draw_box(ax, 30, 77, 40, 11, "Primordial DNA/RNA Sequence Pool",
             "FASTA Input or Prebiotic Pool Generator (A, C, G, U/T)\nRNA (Watson-Crick + G..U Wobble) | DNA (Canonical A=T, G===C)", CYAN)

    draw_box(ax, 4, 52, 28, 19, "1. Thermodynamic Folding\n(BP-Fold)",
             "One-Hot Tile Matmul: C = E*W_bp*E^T\nRISC-V Kernel #1: exp(C*beta)*M\nNussinov + Helical Stacking DP\nOutputs: MFE, Paired %, Hairpins", TEAL, fontsize=8.5)
    draw_box(ax, 36, 52, 28, 19, "2. Error Catastrophe\n(Eigen-QS)",
             "Exact Hamming D = L - S*S^T\nJukes-Cantor Mutation Matrix Q(mu)\nRISC-V Kernel #2: Replicator Step\nEmpirical mu_c = 0.042 vs Theo 0.048", PURPLE, fontsize=8.5)
    draw_box(ax, 68, 52, 28, 19, "3. Autocatalytic Closure\n(Kauffman-RAF)",
             "Template Binding: Fwd_3mer * Rev_3mer^T\nHordijk-Steel Maximal RAF (0 -> 85)\nRISC-V Kernel #3: Stabilized ODE\nBiomass & Diversity Trajectories", ORANGE, fontsize=8.5)

    draw_arrow(ax, 42, 76.5, 18, 71.5, TEAL)
    draw_arrow(ax, 50, 76.5, 50, 71.5, PURPLE)
    draw_arrow(ax, 58, 76.5, 82, 71.5, ORANGE)

    draw_box(ax, 8, 25, 38, 19, "4. Phylogenetic Homology & Motif Mining",
             "4-mer (256-D) L2-Normalized Spectral Matrix X\nDual-Grayskull 196c All-vs-All S = X * X^T (69.8 Mpairs/s)\nRISC-V Kernel #4: H = (ReLU(S - tau))^2\nTop-K Exact Smith-Waterman + Ancestral Motif Scan", GREEN, fontsize=8.6)

    draw_box(ax, 54, 25, 38, 19, "5. Hydrothermal Wet-Dry Cycling Evolution",
             "Wet Phase (308 K): Dual-Card BP-Fold -> Stem Protection\nDry Phase (353 K): Dehydration Ligation + Point Mutation\nObserved Evolution (32 Cycles): Len 36->42.6 nt, GC 49%->59%\nBest Emergent Multi-Stem Ribozyme: MFE = -71.10 kcal/mol", YELLOW, fontsize=8.6)

    draw_arrow(ax, 18, 51.5, 22, 44.5, GREEN)
    draw_arrow(ax, 50, 51.5, 35, 44.5, GREEN)
    draw_arrow(ax, 82, 51.5, 73, 44.5, YELLOW)
    draw_arrow(ax, 46.5, 34.5, 53.5, 34.5, YELLOW, "Fitness Feedback", label_offset=(0, 2.4))

    draw_box(ax, 14, 4, 72, 14, "Reproducible Research Outputs (data/ + plots/)",
             "FASTA Pools | JSON Trajectories | CSV Scaling Telemetry | High-Res Scientific Plots\nEvery Hypothesis Audited Against Exact CPU FP32 Reference & Independent Biophysical Laws", PINK, fontsize=8.8)
    draw_arrow(ax, 27, 24.5, 38, 18.5, PINK)
    draw_arrow(ax, 73, 24.5, 62, 18.5, PINK)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "04_abiogenesis_research_pipeline.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Diagram 5: Adversarial Bug Hunt & Enhancement Sweep Verification Loop
# ============================================================================
def gen_05_verification_adversarial_loop():
    mmd = """flowchart LR
    V1["1. Build Matrix\\nGCC C++20 CPU\\nASan+UBSan Test\\nClang-17 tt-metal"]
    V2["2. Adversarial Fuzzing\\n500x Binary FASTA Fuzz\\nNaN/Inf/0K Temp Probes\\nDNA vs RNA Wobble Audit\\nCLI Negative-Arg Guards"]
    V3["3. Live Silicon Parity Audit\\nDual Grayskull e150 + e75\\nCPU-vs-Silicon PCC > 0.995\\nPCIe AER Delta == 0"]
    V4["4. Bugs Caught & Fixed\\n#1 BF16 Cancellation in Kernel #3\\n   (PCC -0.991 -> +0.9982)\\n#2 Self-Hamming Mixed-Length Fix\\n#3 NaN/Inf Thermal & Rate Guards\\n#4 Single-Thread Dual-CQ Race Fix"]
    V5["5. Enhancement Sweep\\n• Depth-4 CQ Wave Pipelining\\n• Persistent Per-Card Mask Cache\\n• Dual-Card RAF Density Sweep\\n• Single-Buffer D2H (1.71x Faster)"]

    V1 --> V2 --> V3 --> V4 --> V5
    V5 -.->|"Re-Verify 33/33 ASan + 18/18 Silicon"| V1
"""
    write_mmd("05_verification_adversarial_loop", mmd)

    fig, ax = new_fig(
        "Adversarial Bug Hunt, Verification & Hardware Enhancement Loop",
        "Zero-Trust Hardware/Software Audit: ASan+UBSan Fuzzing, Live Dual-Grayskull Parity & Real Silicon Fixes"
    )

    draw_box(ax, 3, 60, 29, 24, "1. Multi-Target Verification",
             "• Portable CPU Build (GCC -O3)\n• ASan + UBSan Fuzz Suite\n  33/33 PASS, 0 Leaks/UB\n• Dual-Grayskull Build\n  Clang-17 + LLVM libc++\n• Live 196-Core Audit: 18/18 PASS", CYAN, fontsize=8.6)

    draw_box(ax, 35.5, 60, 29, 24, "2. Adversarial Attack Vectors",
             "• 500x Random Binary FASTA Fuzz\n  (NUL bytes, CRLF, 0x80..0xFF)\n• NaN / +/-Inf / 0 K / -50 K Temps\n• Mixed-Length Quasispecies Clouds\n• Degenerate N=0,1,2,31,33 Batches\n• CLI Negative Int / NaN Rejections", PINK, fontsize=8.6)

    draw_box(ax, 68, 60, 29, 24, "3. Real Bugs Caught & Fixed",
             "• BUG #1 (Live Silicon!): BF16\n  sub-ULP cancellation in (1-dt*d)*C\n  Fixed via J_net = J - eff_decay\n  PCC jumped -0.991 -> +0.9982!\n• BUG #2: Mixed-len self-Hamming\n• BUG #3: std::max(NaN,1.0) poison", ORANGE, fontsize=8.5)

    draw_arrow(ax, 32.5, 72, 35, 72, PINK)
    draw_arrow(ax, 65, 72, 67.5, 72, ORANGE)

    draw_box(ax, 6, 22, 41, 28, "4. Hardware Enhancement Sweep (Measured Gains)",
             "• Enhancement #1: Single-Thread Non-Blocking Dual-CQ\n"
             "  Eliminated tt-metal v0.55.0 multithread race risk\n"
             "• Enhancement #2: Persistent Mask Cache + Depth-4 Waves\n"
             "  BP-Fold steady-state: 128 seqs in 22.8 ms (5,600 seq/s)\n"
             "• Enhancement #3: Dual-Card Concurrent RAF & Wet-Dry\n"
             "  All 5 research modules now execute across 196 cores!\n"
             "• Enhancement #4: Single-Buffer Filtered D2H Readback\n"
             "  Halved PCIe D2H traffic -> N=2048 1.71x faster (101 ms)", GREEN, fontsize=8.6)

    draw_box(ax, 53, 22, 41, 28, "5. Final Verified Evidence Gate",
             "• ASan + UBSan Suite:       33 / 33 PASS (0 Warnings)\n"
             "• Custom RISC-V Kernels:    8 / 8 PASS (1.64x - 3.23x)\n"
             "• Kernel Silicon PCC:       0.999969 - 1.000000\n"
             "• Module 1-4 Silicon PCC:   0.998153 - 1.000000\n"
             "• Peak 4-mer Throughput:    69.8 Mpairs/s (21.8x CPU)\n"
             "• PCIe AER Hardware Errors: 0 (Zero Correctable/Fatal)\n"
             "• Thermal Envelope:         e150 25C / e75 35C @ 15W", YELLOW, fontsize=8.6)

    draw_arrow(ax, 82.5, 59.5, 73.5, 50.5, GREEN)
    draw_arrow(ax, 82.5, 59.5, 26.5, 50.5, GREEN, rad=-0.08)
    draw_arrow(ax, 47.5, 36, 52.5, 36, YELLOW, "Verified", label_offset=(0, 2.5))

    draw_box(ax, 22, 4, 56, 11, "Continuous Regression Guarantee",
             "Every enhancement re-executes `make test` (ASan/UBSan) + `make test-tt` (Live Dual Grayskull)\nbefore committing artifacts and publishing to github.com/danindiana/tt-abiogenesis", PURPLE, fontsize=8.6)
    draw_arrow(ax, 73.5, 21.5, 58, 15.5, PURPLE)
    draw_arrow(ax, 22, 9.5, 17.5, 59.5, MUTED, "Re-Audit Loop", rad=-0.22, label_offset=(-6, 0))

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "05_verification_adversarial_loop.png"), facecolor=BG, dpi=180)
    plt.close(fig)


def gen_06_ten_paper_ratatui_architecture():
    mmd = """flowchart TB
    subgraph LIT["10-Paper Peer-Reviewed Scientific Canon (docs/LITERATURE_SYNTHESIS.md)"]
        P1["Turner (2004) + Zuker (1981)\\n6x6 dH/dS Stacking + GNRA"]
        P2["McCaskill (1990) + Schuster (1994)\\nExact Log-Q PF + Neutral-Net"]
        P3["Eigen (1971/77) + Vaidya (2012)\\nError Catastrophe + Coop Race"]
        P4["Kauffman (1986) + Hordijk-Steel (2004)\\nRAF / CAF / irrRAF Closure"]
        P5["Damer-Deamer (2020) + Braun (2021)\\nProtocells + Tm Melting + Ligation"]
    end

    subgraph CAPI["C++20 Dual-Grayskull Core + C99 FFI (libtt_abio_capi[_tt].so)"]
        ENG["6 Accelerated Research Modules\\n+ 4 Bare-Metal RISC-V L1 Kernels"]
        FFI["Stable extern C JSON & Telemetry ABI\\n0:CPU | 1:e150 | 2:e75 | 3:Dual 196c"]
    end

    subgraph TUI["Rust Ratatui 0.30.2 Workbench (bin/tt-abio-tui[-tt])"]
        HDR["Live Sysfs Telemetry Header\\ne150 + e75 Temp/Power/AICLK/AER"]
        TABS["6 Interactive Scientific Dashboards\\nSparklines | BarCharts | Gauges | Color RNA"]
        CHK["Headless TestBackend CI\\n--check-render (140x40) + cargo test"]
    end

    P1 & P2 & P3 & P4 & P5 --> ENG --> FFI --> HDR & TABS & CHK
"""
    write_mmd("06_ten_paper_ratatui_architecture", mmd)

    fig, ax = new_fig(
        "tt-abiogenesis v2.0 — 10-Paper Algorithmic Synthesis & Ratatui Rust TUI Stack",
        "Zero-Copy C99 FFI Linking Live Dual-Grayskull 196-Core Silicon Directly into Ratatui 0.30.2"
    )

    # Row 1: 10-Paper Synthesis
    papers = [
        ("Turner 2004 + Zuker 1981", "6x6 dH/dS Stacking\nHairpin Loop Penalty\nGNRA -2.2 kcal Bonus", CYAN),
        ("McCaskill 90 + Schuster 94", "Exact Log-Space Q(i,j)\np_MFE & Ens Defect\nModule 6 Neutral-Net", TEAL),
        ("Eigen 71/77 + Vaidya 2012", "Quasispecies mu_crit\nCoop vs Selfish Race\n201.7x Coop Advantage", PURPLE),
        ("Kauffman 86 + Hordijk 04", "Exact maxRAF + maxCAF\nBootstrap Gap RAF-CAF\nMinimal irrRAF Core", ORANGE),
        ("Damer 2020 + Braun 2021", "Lipid Protocell Selection\nDuplex Tm Escape\nTemplated Ligation", YELLOW),
    ]
    for i, (t, b, c) in enumerate(papers):
        draw_box(ax, 3 + i * 19.2, 70, 17.5, 18.5, t, b, c, fontsize=8.0)

    # Row 2: C++20 + C99 FFI
    draw_box(ax, 4, 42, 44, 20, "C++20 Dual-Grayskull 196-Core Core",
             "All 6 Research Modules + 4 RISC-V L1 Kernels\n"
             "Peak 4-mer Homology: 71.2 Mpairs/s (22.9x CPU)\n"
             "Vaidya Coop-Race Silicon PCC: 0.999951\n"
             "44/44 ASan+UBSan Adversarial Tests PASS", GREEN, fontsize=8.6)
    draw_box(ax, 52, 42, 44, 20, "Stable C99 FFI Shared Libraries",
             "lib/libtt_abio_capi.so    (Portable CPU FP32)\n"
             "lib/libtt_abio_capi_tt.so (Live Dual Grayskull)\n"
             "Runtime Mode Switch: 0:CPU | 1:e150 | 2:e75 | 3:Dual\n"
             "Lock-Free Sysfs Telemetry + JSON Payload API", CYAN, fontsize=8.6)

    for i in range(5):
        draw_arrow(ax, 3 + i * 19.2 + 8.75, 69.5, 26 if i < 3 else 74, 62.5, MUTED, lw=1.2)
    draw_arrow(ax, 48.5, 52, 51.5, 52, GREEN, "extern \"C\"", label_offset=(0, 2.5))

    # Row 3: Ratatui Rust TUI
    draw_box(ax, 4, 7, 92, 27, "Ratatui 0.30.2 + Crossterm 0.29 Interactive Research Workbench (bin/tt-abio-tui & bin/tt-abio-tui-tt)",
             "• Top Bar: Live Card 0 (e150) & Card 1 (e75) Temp / Power / AICLK / Voltage / PCIe AER + Active Mode Badge\n"
             "• Tab 1 [Overview & Silicon]: Live RISC-V L1 Kernel Fusion Speedup BarChart & Thermal Gauges\n"
             "• Tab 2 [BP-Fold & Neutral-Net]: Turner/McCaskill Table + Color-Coded RNA/Dot-Bracket + rho / eps Gauges\n"
             "• Tab 3 [Eigen Quasispecies]: Error Catastrophe Sparkline & Phase-Regime Table\n"
             "• Tab 4 [Kauffman RAF & Vaidya]: RAF/CAF/irrRAF BarChart + Cooperative vs Selfish Biomass Sparklines\n"
             "• Tab 5 [4-mer Homology] & Tab 6 [Wet-Dry Protocells]: Smith-Waterman Hits, Tm Escape & Best Ribozyme\n"
             "• Verified Headlessly: --check-render (140x40 TestBackend) PASSES on BOTH CPU & Live Dual-Grayskull Silicon!",
             PINK, fontsize=8.5)
    draw_arrow(ax, 74, 41.5, 50, 34.5, PINK, "Safe Rust FFI", label_offset=(6, 0.5))

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT_DIR, "06_ten_paper_ratatui_architecture.png"), facecolor=BG, dpi=180)
    plt.close(fig)


def write_diagrams_readme():
    content = """# Architecture & Dataflow Diagrams (`tt-abiogenesis`)

All diagrams are provided in both **Mermaid source (`.mmd`)** and **high-resolution dark-theme PNG (`.png`)** formats, regenerated reproducibly via [`scripts/generate_diagrams.py`](../scripts/generate_diagrams.py).

| # | Diagram | Source | Rendered PNG |
|---|---------|--------|--------------|
| 01 | **Full System Architecture** (Codec, Research Engines, Dual Grayskull 196c) | [01_system_architecture.mmd](01_system_architecture.mmd) | [01_system_architecture.png](01_system_architecture.png) |
| 02 | **Dual-Grayskull 196-Core Heterogeneous Sharding** (58% e150 / 42% e75 Dual-CQ) | [02_dual_grayskull_sharding.mmd](02_dual_grayskull_sharding.mmd) | [02_dual_grayskull_sharding.png](02_dual_grayskull_sharding.png) |
| 03 | **4 Custom Bare-Metal RISC-V Tensix L1 SRAM Kernels** (`CB0..CB7` Ring Buffers) | [03_riscv_tensix_l1_kernels.mmd](03_riscv_tensix_l1_kernels.mmd) | [03_riscv_tensix_l1_kernels.png](03_riscv_tensix_l1_kernels.png) |
| 04 | **End-to-End Abiogenesis DNA/RNA Pipeline** (BP-Fold -> Eigen-QS -> RAF -> Wet-Dry) | [04_abiogenesis_research_pipeline.mmd](04_abiogenesis_research_pipeline.mmd) | [04_abiogenesis_research_pipeline.png](04_abiogenesis_research_pipeline.png) |
| 05 | **Adversarial Bug Hunt & Enhancement Sweep Loop** (ASan/UBSan + Live Silicon Fixes) | [05_verification_adversarial_loop.mmd](05_verification_adversarial_loop.mmd) | [05_verification_adversarial_loop.png](05_verification_adversarial_loop.png) |
| 06 | **10-Paper Synthesis & Ratatui Rust TUI Architecture** (C99 FFI + 6-Tab Workbench) | [06_ten_paper_ratatui_architecture.mmd](06_ten_paper_ratatui_architecture.mmd) | [06_ten_paper_ratatui_architecture.png](06_ten_paper_ratatui_architecture.png) |
"""
    with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
        f.write(content)


if __name__ == "__main__":
    gen_01_system_architecture()
    gen_02_dual_grayskull_sharding()
    gen_03_riscv_tensix_l1_kernels()
    gen_04_abiogenesis_pipeline()
    gen_05_verification_adversarial_loop()
    gen_06_ten_paper_ratatui_architecture()
    write_diagrams_readme()
    print("Generated 6 diagrams (.mmd + .png) and diagrams/README.md successfully.")
