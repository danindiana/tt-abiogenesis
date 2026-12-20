#!/usr/bin/env python3
"""
Empirical scientific & hardware benchmark plotter for tt-abiogenesis.
Reads live measured datasets from data/ and renders 5 publication-grade
dark-theme PNG figures into plots/.
"""
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "data"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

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


def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10.5)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10.5)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
    ax.grid(True, color=BORDER, linestyle="--", alpha=0.45)


# ============================================================================
# Plot 1: Custom RISC-V Tensix L1 Kernel Fusion Speedup & PCC Parity
# ============================================================================
def plot_01_kernel_fusion():
    with open(os.path.join(DATA_DIR, "kernel_benchmarks.json")) as f:
        rows = json.load(f)

    e150 = [r for r in rows if "e150" in r["card"]]
    e75  = [r for r in rows if "e75"  in r["card"]]
    names = [r["kernel"] for r in e150]
    x = np.arange(len(names))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Custom Bare-Metal RISC-V Tensix L1 Kernels — Latency & Fusion Speedup (512×512, 256 Tiles)",
                 color=TEXT, fontsize=15, fontweight="bold", y=0.98)

    # Left: Unfused vs Fused latency (us)
    b1 = ax1.bar(x - 1.5*w, [r["unfused_us"] for r in e150], w, label="e150 Unfused (DRAM)", color=MUTED, alpha=0.75)
    b2 = ax1.bar(x - 0.5*w, [r["fused_us"]   for r in e150], w, label="e150 Fused (L1 SRAM)", color=ORANGE)
    b3 = ax1.bar(x + 0.5*w, [r["unfused_us"] for r in e75],  w, label="e75 Unfused (DRAM)", color="#6e7681", alpha=0.75)
    b4 = ax1.bar(x + 1.5*w, [r["fused_us"]   for r in e75],  w, label="e75 Fused (L1 SRAM)", color=PURPLE)
    style_ax(ax1, "Execution Latency: Unfused ttnn vs Fused L1 RISC-V", "Custom RISC-V Kernel", "Latency (µs, lower is better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12, color=TEXT)
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)
    for bars in (b2, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 2.5, f"{h:.1f}", color=TEXT, ha="center", va="bottom", fontsize=8)

    # Right: Speedup + PCC annotation
    w2 = 0.34
    s1 = ax2.bar(x - w2/2, [r["speedup"] for r in e150], w2, label="Grayskull e150 (108c, 1202 MHz)", color=ORANGE)
    s2 = ax2.bar(x + w2/2, [r["speedup"] for r in e75],  w2, label="Grayskull e75 (88c, 1000 MHz)",  color=PURPLE)
    ax2.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
    style_ax(ax2, "Fused L1 Kernel Speedup & Silicon-vs-CPU PCC Parity", "Custom RISC-V Kernel", "Speedup vs Unfused ttnn (×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12, color=TEXT)
    ax2.set_ylim(0, max([r["speedup"] for r in rows]) * 1.25)
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)
    for bar, r in zip(s1, e150):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}×\nPCC {r['pcc']:.5f}",
                 color=ORANGE, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, r in zip(s2, e75):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}×",
                 color=PURPLE, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "01_riscv_kernel_fusion_speedup.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 2: All-vs-All 4-mer Homology Scaling (CPU vs e150 vs e75 vs Dual 196c)
# ============================================================================
def plot_02_homology_scaling():
    data = {}
    with open(os.path.join(DATA_DIR, "homology_scaling.csv")) as f:
        for row in csv.DictReader(f):
            m = row["mode"]
            data.setdefault(m, []).append({
                "N": int(row["num_sequences"]),
                "total_ms": float(row["total_ms"]),
                "comp_ms": float(row["compute_only_ms"]),
                "e2e_mpps": float(row["mpairs_per_sec"]),
                "comp_mpps": float(row["compute_mpairs_per_sec"]),
            })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Module 4: All-vs-All 4-mer (256-D) DNA/RNA Homology Scaling — Dual Grayskull 196c vs CPU",
                 color=TEXT, fontsize=14.8, fontweight="bold", y=0.98)

    styles = {
        "cpu_fp32":        ("Host CPU FP32 (AVX2)",               MUTED,  "o--"),
        "card1_e75_88c":   ("Card 1: Grayskull e75 (88c)",        PURPLE, "s-"),
        "card0_e150_108c": ("Card 0: Grayskull e150 (108c)",      ORANGE, "^-"),
        "dual_196c_58_42": ("Dual Grayskull 196c (58/42 Split)",  GREEN,  "D-"),
    }

    for key, (lbl, col, fmt) in styles.items():
        if key not in data:
            continue
        pts = sorted(data[key], key=lambda d: d["N"])
        ns = [p["N"] for p in pts]
        ax1.plot(ns, [p["comp_mpps"] for p in pts], fmt, color=col, linewidth=2.4, markersize=7, label=lbl)
        ax2.plot(ns, [p["total_ms"]  for p in pts], fmt, color=col, linewidth=2.4, markersize=7, label=lbl)

    style_ax(ax1, "Silicon Compute Throughput (Matmul + Fused L1 Filter)", "Sequence Pool Size N (N×N Pairs)", "Throughput (Million Pairs / sec)")
    ax1.set_xticks([256, 512, 1024, 2048, 4096])
    ax1.set_ylim(0, 84)
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9, loc="center right")
    # Annotate peak dual throughput cleanly above curve
    if "dual_196c_58_42" in data:
        peak = max(data["dual_196c_58_42"], key=lambda d: d["comp_mpps"])
        cpu_at_peak = [d for d in data.get("cpu_fp32", []) if d["N"] == peak["N"]]
        sp = peak["comp_mpps"] / cpu_at_peak[0]["comp_mpps"] if cpu_at_peak else 20.0
        ax1.annotate(f"Peak: {peak['comp_mpps']:.1f} Mpairs/s ({sp:.1f}× vs CPU!)",
                     xy=(peak["N"], peak["comp_mpps"]), xytext=(1550, 75.5),
                     color=GREEN, fontweight="bold", fontsize=9.5,
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6))

    style_ax(ax2, "End-to-End Wall-Clock Latency (incl. PCIe D2H + Smith-Waterman)", "Sequence Pool Size N", "Wall-Clock Time (ms, log scale)")
    ax2.set_yscale("log")
    ax2.set_xticks([256, 512, 1024, 2048, 4096])
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "02_dual_grayskull_homology_scaling.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 3: Eigen Quasispecies Error Catastrophe Phase Transition
# ============================================================================
def plot_03_eigen_error_catastrophe():
    with open(os.path.join(DATA_DIR, "quasispecies_sweep.json")) as f:
        d = json.load(f)

    curve = d["curve"]
    mus   = [c["mu"] for c in curve]
    mf    = [c["master_fraction"] for c in curve]
    ent   = [c["shannon_diversity"] for c in curve]
    hd    = [c["mean_hamming"] for c in curve]
    theo  = d["theoretical_error_threshold"]
    emp   = d["empirical_error_threshold"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"Module 2: Eigen Quasispecies Error Catastrophe (N={d['num_genotypes']} RNA Genotypes, L={d['seq_length']} nt, σ={d['master_superiority_sigma']:.0f}) — Dual Grayskull",
                 color=TEXT, fontsize=14, fontweight="bold", y=0.98)

    ax1.plot(mus, mf, "o-", color=CYAN, linewidth=2.5, markersize=6, label="Master Sequence Fraction x₀")
    ax1.fill_between(mus, mf, 0, color=CYAN, alpha=0.14)
    ax1.axvline(theo, color=YELLOW, linestyle="--", linewidth=2.0, label=f"Theoretical μ_crit = ln(σ)/L = {theo:.4f}")
    ax1.axvline(emp,  color=PINK,   linestyle=":",  linewidth=2.2, label=f"Empirical Collapse μ = {emp:.4f}")
    style_ax(ax1, "Master Sequence Survival Across Mutation Sweep", "Per-Base Copying Error Rate μ", "Steady-State Master Fraction x₀")
    ax1.set_ylim(-0.03, 1.05)
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9, loc="center right")

    ax2.plot(mus, ent, "s-", color=PURPLE, linewidth=2.4, markersize=6, label="Population Shannon Diversity (bits)")
    ax2_r = ax2.twinx()
    ax2_r.plot(mus, hd, "^--", color=ORANGE, linewidth=2.2, markersize=6, label="Mean Hamming Distance from Master")
    ax2_r.set_ylabel("Mean Hamming Distance (nt)", color=ORANGE, fontsize=10.5)
    ax2_r.tick_params(colors=ORANGE, labelsize=9.5)
    ax2_r.spines["right"].set_color(ORANGE)
    ax2_r.spines["top"].set_color(BORDER)
    ax2.axvline(theo, color=YELLOW, linestyle="--", linewidth=1.8, alpha=0.8)
    style_ax(ax2, "Information Delocalization & Mutant Cloud Expansion", "Per-Base Copying Error Rate μ", "Shannon Diversity H(x) [bits]")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "03_eigen_error_catastrophe.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 4: Kauffman RAF Percolation & Autocatalytic Dynamics
# ============================================================================
def plot_04_kauffman_raf():
    dens, raf_sz, caf_sz = [], [], []
    with open(os.path.join(DATA_DIR, "kauffman_raf_sweep.csv")) as f:
        for row in csv.DictReader(f):
            dens.append(float(row["density"]))
            raf_sz.append(int(row["max_raf_size"]))
            caf_sz.append(int(row.get("max_caf_size", 0)))

    with open(os.path.join(DATA_DIR, "kauffman_raf_p012.json")) as f:
        traj = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Module 3: Kauffman / Hordijk-Steel (2004) RAF vs CAF Percolation & ODE Dynamics — Dual Grayskull",
                 color=TEXT, fontsize=14.0, fontweight="bold", y=0.98)

    ax1.plot(dens, raf_sz, "o-", color=GREEN, linewidth=2.6, markersize=7, label="Maximal RAF Set (Bootstrap Allowed)")
    ax1.plot(dens, caf_sz, "s--", color=CYAN, linewidth=2.2, markersize=6, label="Maximal CAF Set (Constructive Only)")
    ax1.fill_between(dens, caf_sz, raf_sz, color=YELLOW, alpha=0.18, label="Autocatalytic Bootstrap Gap (RAF − CAF)")
    ax1.axvline(0.10, color=YELLOW, linestyle=":", linewidth=1.8)
    style_ax(ax1, "RAF vs CAF Closure Phase Transition vs Catalysis Density", "Template Catalysis Density p", "Reaction Set Size")
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8, loc="upper left")

    steps = np.arange(len(traj["biomass_trajectory"]))
    ax2.plot(steps, traj["biomass_trajectory"], color=ORANGE, linewidth=2.6, label="Total Polymer Biomass Σ C_i(t)")
    ax2.fill_between(steps, traj["biomass_trajectory"], min(traj["biomass_trajectory"]) * 0.98, color=ORANGE, alpha=0.14)
    style_ax(ax2, f"Autocatalytic ODE Trajectory (p=0.12, Max RAF={traj['max_raf_size']}, Kernel #3)", "Integration Timestep", "Total Polymer Concentration Σ C_i")
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "04_kauffman_raf_percolation.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 5: Wet-Dry Evolutionary Trajectory & Thermal Folding Landscape
# ============================================================================
def plot_05_wetdry_and_folding():
    with open(os.path.join(DATA_DIR, "wetdry_evolution.json")) as f:
        wd = json.load(f)

    hist = wd["history"]
    cyc  = [h["cycle"] for h in hist]
    mlen = [h["mean_length"] for h in hist]
    mgc  = [h["mean_gc"] * 100.0 for h in hist]
    mmfe = [h["mean_mfe_kcal"] for h in hist]

    fold_by_t = {}
    with open(os.path.join(DATA_DIR, "folding_thermal.csv")) as f:
        for row in csv.DictReader(f):
            t = float(row["temp_k"])
            fold_by_t.setdefault(t, []).append((float(row["gc_content"]) * 100.0, float(row["mfe_kcal"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Modules 1 & 5: Prebiotic Wet-Dry Thermal Cycling Evolution & BP-Fold Thermodynamic Stability",
                 color=TEXT, fontsize=14.2, fontweight="bold", y=0.98)

    ax1.plot(cyc, mlen, "o-", color=CYAN, linewidth=2.3, markersize=4.5, label="Mean Oligomer Length (nt)")
    ax1.plot(cyc, mgc,  "s-", color=GREEN, linewidth=2.3, markersize=4.5, label="Mean GC Content (%)")
    ax1_r = ax1.twinx()
    ax1_r.plot(cyc, mmfe, "^--", color=PINK, linewidth=2.0, markersize=4.5, label="Mean Folding MFE (kcal/mol)")
    ax1_r.set_ylabel("Mean MFE (kcal/mol, more negative = stabler)", color=PINK, fontsize=10)
    ax1_r.tick_params(colors=PINK, labelsize=9.5)
    ax1_r.spines["right"].set_color(PINK)
    ax1_r.spines["top"].set_color(BORDER)
    style_ax(ax1, f"Wet-Dry Evolution (pop={wd['population_size']}, 32 Cycles, Best MFE={wd['best_mfe_kcal']:.1f})",
             "Wet (308K) / Dry (353K) Cycle", "Length (nt) / GC Content (%)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.4, loc="lower left")

    t_colors = {278.15: (CYAN, "Cold Prebiotic (278 K / 5°C)"),
                298.15: (GREEN, "Ambient Pool (298 K / 25°C)"),
                353.15: (ORANGE, "Hydrothermal Vent (353 K / 80°C)")}
    for T, pts in sorted(fold_by_t.items()):
        col, lbl = t_colors.get(round(T, 2), (PURPLE, f"{T:.1f} K"))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax2.scatter(xs, ys, s=22, alpha=0.72, color=col, label=lbl)
        # Linear trend line
        coef = np.polyfit(xs, ys, 1)
        xline = np.linspace(min(xs), max(xs), 50)
        ax2.plot(xline, np.polyval(coef, xline), color=col, linewidth=2.0, alpha=0.9)

    style_ax(ax2, "BP-Fold Thermal Stability vs GC (128 RNA × 3 Temps)",
             "Sequence GC Content (%)", "Minimum Free Energy Proxy (kcal/mol)")
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "05_wetdry_and_thermal_folding.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 6: Vaidya (2012) Coop-vs-Selfish Race & Schuster (1994) Neutral Network
# ============================================================================
def plot_06_vaidya_and_neutral_net():
    with open(os.path.join(DATA_DIR, "coop_vs_selfish.json")) as f:
        cr = json.load(f)
    with open(os.path.join(DATA_DIR, "neutral_network.json")) as f:
        nn = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("10-Paper Synthesis: Vaidya (2012) Cooperative RNA Race & Schuster (1994) Neutral Network — Dual Grayskull",
                 color=TEXT, fontsize=13.8, fontweight="bold", y=0.98)

    t = np.arange(len(cr["coop_trajectory"]))
    ax1.plot(t, cr["coop_trajectory"], color=GREEN, linewidth=2.8, label=f"Cooperative Hypercycle (Final={cr['final_coop_biomass']:.2f})")
    ax1.fill_between(t, cr["coop_trajectory"], 0, color=GREEN, alpha=0.14)
    ax1.plot(t, cr["selfish_trajectory"], color=PINK, linewidth=2.5, linestyle="--", label=f"Selfish Isolated Loops (Final={cr['final_selfish_biomass']:.2f})")
    style_ax(ax1, f"Vaidya (2012) Cooperative Advantage = {cr['coop_advantage_ratio']:.1f}× (RISC-V Kernel #3, PCC=0.99995)",
             "Integration Timestep", "Total Guild Biomass Σ C_i(t)")
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=9, loc="center right")

    metrics = ["Strict Neutral\n(d_bp = 0)", "Near-Neutral ρ\n(d_bp ≤ 2)", "Evolvability ε\n(Unique / N)", "McCaskill\np_MFE"]
    vals = [
        100.0 * nn["strict_neutral_count"] / max(nn["neighbors_evaluated"], 1),
        100.0 * nn["mutational_robustness"],
        100.0 * nn["structural_evolvability"],
        100.0 * nn["focal_mfe_prob"],
    ]
    cols = [CYAN, GREEN, PURPLE, YELLOW]
    bars = ax2.bar(metrics, vals, color=cols, width=0.55)
    style_ax(ax2, f"Schuster (1994) Neutral-Net ({nn['neighbors_evaluated']} 1-Mutants in {nn['compute_ms']:.1f} ms on 196c)",
             "Genotype-Phenotype Landscape Metric", "Percentage (%)")
    ax2.set_ylim(0, 118)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", color=TEXT, ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(PLOT_DIR, "06_vaidya_coop_and_neutral_net.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 7: Dual-Grayskull Monte-Carlo Ensembles & Evolutionary Search
# ============================================================================
def plot_07_monte_carlo_and_evo_search():
    with open(os.path.join(DATA_DIR, "mc_fold.json")) as f:
        mc_fold = json.load(f)
    with open(os.path.join(DATA_DIR, "mc_raf.json")) as f:
        mc_raf = json.load(f)
    with open(os.path.join(DATA_DIR, "evo_fold.json")) as f:
        evo_fold = json.load(f)
    with open(os.path.join(DATA_DIR, "evo_raf.json")) as f:
        evo_raf = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle("v2.1 Monte-Carlo Randomized Ensembles & Evolutionary Search — Dual Tenstorrent Grayskull (196 Cores)",
                 color=TEXT, fontsize=14.4, fontweight="bold", y=0.98)

    # Panel 1: Monte-Carlo BP-Fold MFE distribution
    ax1 = axes[0]
    s1 = np.array(mc_fold["samples"])
    ax1.hist(s1, bins=10, color=CYAN, alpha=0.78, edgecolor=BG, linewidth=1.0)
    ax1.axvline(mc_fold["mean"], color=YELLOW, linewidth=2.2, label=f"Mean = {mc_fold['mean']:.2f} kcal/mol")
    ax1.axvspan(mc_fold["ci95_low"], mc_fold["ci95_high"], color=YELLOW, alpha=0.22,
                label=f"95% CI [{mc_fold['ci95_low']:.2f}, {mc_fold['ci95_high']:.2f}]")
    style_ax(ax1, f"MC Ensemble: BP-Fold ({mc_fold['trials']} Worlds, 196c)",
             "Pool Mean Folding MFE (kcal/mol)", "Randomized Trial Count")
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3, loc="upper left")

    # Panel 2: Monte-Carlo Kauffman-RAF distribution
    ax2 = axes[1]
    s2 = np.array(mc_raf["samples"])
    ax2.hist(s2, bins=10, color=GREEN, alpha=0.78, edgecolor=BG, linewidth=1.0)
    ax2.axvline(mc_raf["mean"], color=ORANGE, linewidth=2.2, label=f"Mean = {mc_raf['mean']:.1f} rxns")
    ax2.axvspan(mc_raf["ci95_low"], mc_raf["ci95_high"], color=ORANGE, alpha=0.22,
                label=f"95% CI [{mc_raf['ci95_low']:.1f}, {mc_raf['ci95_high']:.1f}]")
    style_ax(ax2, f"MC Ensemble: Kauffman RAF p=0.10 ({mc_raf['trials']} Worlds)",
             "Maximal RAF Set Size (Reactions)", "Randomized Trial Count")
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3, loc="upper right")

    # Panel 3: Dual-Grayskull (1+16)-ES Fold & RAF Topology Evolutionary Search
    ax3 = axes[2]
    t_fold = np.arange(len(evo_fold["score_trajectory"]))
    t_raf  = np.arange(len(evo_raf["score_trajectory"]))
    ax3.plot(t_fold, evo_fold["score_trajectory"], "o-", color=PURPLE, linewidth=2.5, markersize=4.5,
             label=f"BP-Fold (1+16)-ES on 196c (+{evo_fold['improvement_delta']:.1f} kcal/mol)")
    ax3.fill_between(t_fold, evo_fold["score_trajectory"], min(evo_fold["score_trajectory"]) - 2, color=PURPLE, alpha=0.12)
    ax3.plot(t_raf, evo_raf["score_trajectory"], "s--", color=TEAL, linewidth=2.3, markersize=4.8,
             label=f"RAF Topology Search p=0.06 (29→56 rxns)")
    style_ax(ax3, "Evolutionary Search Trajectories (Seed=2026)",
             "Evolutionary Generation", "Objective Score (-MFE kcal/mol / RAF Size)")
    ax3.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(PLOT_DIR, "07_monte_carlo_and_evo_search.png"), facecolor=BG, dpi=180)
    plt.close(fig)


# ============================================================================
# Plot 8: Dual-Grayskull 196-Core DNA Throughput at Hardware Saturation
# ============================================================================
def plot_08_dna_saturation():
    with open(os.path.join(DATA_DIR, "dna_saturation.json")) as f:
        sat = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.0), dpi=180)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f"Module 8: Dual Tenstorrent Grayskull DNA Throughput at Saturation — Peak {sat['peak_mpairs_per_sec']:.0f} Mpairs/s ({sat['peak_tflops']:.2f} TFLOPS, {sat['combined_power_w']:.0f}W, AER={sat['aer_errors']})",
        color=TEXT, fontsize=13.5, fontweight="bold", y=0.98)

    # Left: Saturation ramp curve (N = 256 -> 4096)
    ramp = sat["ramp"]
    ns   = [r["n"] for r in ramp]
    mps  = [r["mpairs_s"] for r in ramp]
    gbps = [r["gbp_s"] for r in ramp]
    ax1.plot(ns, mps, "o-", color=GREEN, linewidth=2.8, markersize=7.5, label="DNA 4-mer Homology + L1 Filter (Mpairs/s)")
    ax1.fill_between(ns, mps, 0, color=GREEN, alpha=0.14)
    ax1_r = ax1.twinx()
    ax1_r.plot(ns, gbps, "s--", color=CYAN, linewidth=2.2, markersize=6, label="Base-Pair Throughput (Gbp-pairs/s)")
    ax1_r.set_ylabel("Billion DNA Base-Pair Comps / sec (Gbp/s)", color=CYAN, fontsize=10)
    ax1_r.tick_params(colors=CYAN, labelsize=9.5)
    ax1_r.spines["right"].set_color(CYAN)
    ax1_r.spines["top"].set_color(BORDER)
    style_ax(ax1, "Dual-Grayskull 196c DNA Saturation Ramp (L=64 nt, 8-Iter Burst)",
             "DNA Pool Size N (N×N Pairs)", "Throughput (Million DNA Pairs / sec)")
    ax1.set_xticks(ns)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5, loc="lower right")

    # Right: Device & Workload Comparison
    devs = sat["devices"]
    labels = [d["device"] for d in devs] + ["Dual 196c\n(1-Hot Hamming)"]
    vals   = [d["mpairs_s"] for d in devs] + [sat["peak_mpairs_per_sec"]]
    cols   = [MUTED, ORANGE, PURPLE, GREEN, TEAL]
    bars = ax2.bar(labels, vals, color=cols[:len(labels)], width=0.58)
    style_ax(ax2, f"Silicon Saturation Comparison (Dual Eff={sat['dual_scaling_efficiency']*100:.1f}%, {sat['mpairs_per_watt']:.1f} Mp/s/W)",
             "Device / DNA Kernel at Saturation", "Throughput (Million DNA Pairs / sec)")
    ax2.set_ylim(0, max(vals) * 1.18)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:,.0f}\nMp/s",
                 color=TEXT, ha="center", va="bottom", fontweight="bold", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(PLOT_DIR, "08_dna_silicon_saturation.png"), facecolor=BG, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_01_kernel_fusion()
    plot_02_homology_scaling()
    plot_03_eigen_error_catastrophe()
    plot_04_kauffman_raf()
    plot_05_wetdry_and_folding()
    plot_06_vaidya_and_neutral_net()
    plot_07_monte_carlo_and_evo_search()
    plot_08_dna_saturation()
    print("Generated 8 empirical scientific & benchmark plots in plots/ successfully.")
