# Computational Abiogenesis Literature Synthesis (10 Landmark Papers → `tt-abiogenesis` v2.0)

This document distills ten peer-reviewed foundational papers spanning prebiotic thermodynamics, RNA secondary structure folding, quasispecies dynamics, neutral networks, reflexively autocatalytic sets, cooperative ribozyme networks, and hydrothermal wet-dry cycling, and maps each paper's best-of-breed mathematical mechanism directly into the `tt-abiogenesis` C++20 + Dual Tenstorrent Grayskull (196-core) architecture.

---

## Executive Matrix: 10 Papers → Algorithmic Upgrades

| # | Paper | Core Scientific Insight | Concrete Integration in `tt-abiogenesis` v2.0 |
|---|---|---|---|
| **1** | **Eigen (1971)**, *Naturwissenschaften* 58, 465–523 | Imperfectly copying macromolecules evolve as a *quasispecies* mutant cloud; genetic information delocalizes above the error threshold $\mu_{\text{crit}} \approx \frac{\ln \sigma}{L}$. | Module 2 (`Eigen-QS`): Exact Hamming distance via Tensix HiFi4 matmul $D_H = L - S S^T$, Perron-Frobenius growth eigenvalue tracking, and fused RISC-V Kernel #2. |
| **2** | **Eigen & Schuster (1977)**, *Naturwissenschaften* 64, 541–565 | Cyclic catalytic cooperation (*hypercycles*: $A \to B \to C \to A$) overcomes Eigen's single-molecule length barrier and stabilizes multi-gene information. | Module 3 (`Kauffman-RAF` / Hypercycle): Cyclic cooperative catalytic matrix topology & parasite-invasion stability testing. |
| **3** | **Zuker & Stiegler (1981)**, *Nucleic Acids Res.* 9(1), 133–148 | True RNA secondary structure thermodynamics requires decomposing folds into helical stacks, length-dependent hairpin loops, bulges, and multibranch bifurcations. | Module 1 (`BP-Fold` v2): Upgraded DP incorporating length-dependent hairpin initiation penalties $\Delta G_{\text{hp}}(l)$, GNRA tetraloop bonus ($-2.2\text{ kcal/mol}$), and nearest-neighbor coaxial/helical stacking. |
| **4** | **Kauffman (1986)**, *J. Theor. Biol.* 119(1), 1–24 | Beyond a critical molecular diversity & catalysis density, a random polymer soup undergoes a percolation phase transition into a collectively self-sustaining autocatalytic set. | Module 3 (`Kauffman-RAF`): Dual-Grayskull concurrent catalysis-density percolation sweeps + stabilized BF16 mass-action/logistic ODE integration (RISC-V Kernel #3). |
| **5** | **McCaskill (1990)**, *Biopolymers* 29(6–7), 1105–1119 | Real RNA exists as a Boltzmann conformational ensemble; exact $\mathcal{O}(L^3)$ partition function $Q(i,j)$ yields ensemble free energy $\Delta G_{\text{ens}} = -RT \ln Q$, MFE occupancy $p_{\text{MFE}}$, and structural Shannon entropy. | Module 1 (`BP-Fold` v2): Added exact log-sum-exp **McCaskill Partition Function DP** (`mccaskill_partition_cpu`) computing $\Delta G_{\text{ens}}$, $p_{\text{MFE}} = \exp(-(\text{MFE} - \Delta G_{\text{ens}})/RT)$, and structural diversity! |
| **6** | **Schuster, Fontana, Stadler & Hofacker (1994)**, *Proc. R. Soc. B* 255, 279–284 | Sequence-to-structure maps form percolating **neutral networks**; prebiotic evolvability hinges on balancing **mutational robustness ($\rho$)** and **structural innovation ($\epsilon$)**. | **NEW Module 6 (`Neutral-Net`)**: Evaluates 1-mutant sequence neighborhoods across Dual Grayskull 196 cores to measure exact base-pair distance, mutational robustness $\rho$, and structural evolvability $\epsilon$! |
| **7** | **Mathews, Disney, Childs, Schroeder, Zuker & Turner (2004)**, *PNAS* 101(19), 7287–7292 | Sequence-specific nearest-neighbor stacking enthalpies/entropies ($\Delta H^\circ, \Delta S^\circ$) at temperature $T$ via $\Delta G(T) = \Delta H^\circ - T \Delta S^\circ$ accurately capture helix stability and terminal AU/GU penalties. | Module 1 (`BP-Fold` v2): Integrated the **6×6 Turner 2004 base-pair stacking table (`AU, CG, GC, UA, GU, UG`)** with exact $\Delta H^\circ / \Delta S^\circ$ temperature scaling across cold (278 K), ambient (298 K), and vent (353 K) regimes! |
| **8** | **Hordijk & Steel (2004)**, *J. Theor. Biol.* 227(4), 451–461 | Formalized **RAF**, **CAF** (Constructively Autocatalytic), and **irrRAF** (Irreducible RAF core) sets with a polynomial-time detection algorithm showing linear catalysis growth suffices. | Module 3 (`Kauffman-RAF` v2): Added **CAF closure detection** and **minimal irreducible RAF (`irrRAF`) core extraction** alongside maximal RAF percolation. |
| **9** | **Vaidya, Manapat, Chen, Xulvi-Brunet, Hayden & Lehman (2012)**, *Nature* 491, 72–77 | Experimental *Azoarcus* RNA fragments spontaneously assemble into **cooperative cross-catalytic networks** that kinetically outcompete isolated **selfish autocatalytic loops**. | Module 3B (`Coop-vs-Selfish` Race): Direct head-to-head Dual-Grayskull kinetic competition between cooperative cross-catalytic networks and selfish loops via RISC-V Kernel #3, quantifying cooperative advantage ratio! |
| **10** | **Damer & Deamer (2020)**, *Astrobiology* 20(4), 429–452 *(with templated ligation kinetics from **Rosenberger et al., Phys. Rev. X 2021** & **Toyabe & Braun, Phys. Rev. X 2019**)* | Terrestrial volcanic hot-spring wet-dry cycles encapsulate oligomers into **protocells**, use evaporative condensation + **templated cooperative ligation** to elongate strands, and use hydration/thermal melting to overcome **duplex product inhibition**, producing bimodal length distributions & symmetry breaking. | Module 5 (`WetDry-Sim` v2): Added **protocell vesicle compartmentalization** (multi-vesicle group selection), **duplex $T_m$ product-inhibition melting dynamics**, **templated overlap ligation**, and **strand-length bimodality / symmetry-breaking metrics**! |

---

## Detailed Distillation & Mathematical Formulations

### 1. Turner 2004 Nearest-Neighbor Stacking & Zuker Loop Penalties (Papers #3 & #7)
Rather than treating every base pair identically regardless of sequence context, `tt-abiogenesis` v2.0 evaluates closing pair $(i, j)$ stacked onto inner pair $(i+1, j-1)$ using the **6×6 Turner 2004 $(\Delta H^\circ, \Delta S^\circ)$ thermodynamic table**:
$$\Delta G_{\text{stack}}(p_{\text{outer}}, p_{\text{inner}}, T) = \Delta H^\circ(p_{\text{outer}}, p_{\text{inner}}) - T \cdot \Delta S^\circ(p_{\text{outer}}, p_{\text{inner}})$$
where $p \in \{\text{AU}, \text{CG}, \text{GC}, \text{UA}, \text{GU}, \text{UG}\}$. At $T = 310.15\text{ K}$ (37 °C):
- `5'-GC-3' / 3'-CG-5'` yields **−3.42 kcal/mol** ($\Delta H^\circ = -14.88$, $\Delta S^\circ = -36.9\text{ eu}$)
- `5'-CG-3' / 3'-GC-5'` yields **−2.36 kcal/mol** ($\Delta H^\circ = -10.64$, $\Delta S^\circ = -26.7\text{ eu}$)
- `5'-AU-3' / 3'-UA-5'` yields **−1.10 kcal/mol** ($\Delta H^\circ = -9.38$, $\Delta S^\circ = -26.7\text{ eu}$)
- Hairpin initiation loop entropy penalty $\Delta G_{\text{hairpin}}(l)$ penalizes loops of size $l \ge 3$ ($+5.4\text{ kcal/mol}$ at $l=3$, $+5.6\text{ kcal/mol}$ at $l=4$, scaling logarithmically via $+1.75 R T \ln(l/9)$ for $l > 9$), while canonical **GNRA tetraloops** (`GAAA, GAGA, GGAA, GUGA`, etc.) receive an experimental **−2.2 kcal/mol** stabilization bonus!

### 2. Exact McCaskill Equilibrium Partition Function (Paper #5)
To capture thermal conformational fluctuations beyond a single MFE point estimate, `mccaskill_partition_cpu()` computes the exact log-space partition function $Q(i, j)$ over all valid nested secondary structures on sub-interval $[i, j]$:
$$Q(i, j) = Q(i, j-1) + \sum_{k=i}^{j-4} Q(i, k-1) \cdot Q^b(k, j)$$
where $Q^b(k, j)$ sums over hairpin closure and stacked/internal/multibranch structures closed by base pair $(k, j)$ in log-sum-exp arithmetic (immune to floating-point overflow at all temperatures $T > 1\text{ K}$). From $Q(0, L-1)$ we extract:
- **Ensemble Free Energy:** $\Delta G_{\text{ens}} = -R T \ln Q(0, L-1)$
- **MFE Ground-State Probability:** $p_{\text{MFE}} = \exp\!\left(-\frac{\Delta G_{\text{MFE}} - \Delta G_{\text{ens}}}{R T}\right) \in (0, 1]$
- **Thermodynamic Ensemble Defect Proxy:** $\Delta\Delta G = \Delta G_{\text{MFE}} - \Delta G_{\text{ens}} \ge 0$ (small $\Delta\Delta G \implies$ crisp, well-defined ribozyme ground state!)

### 3. RNA Genotype-Phenotype Neutral Networks (Paper #6)
For any focal sequence $s$ of length $L$ with MFE dot-bracket fold $\phi(s)$, **Module 6 (`Neutral-Net`)** generates a systematic 1-point mutant neighborhood $\mathcal{N}_1(s)$ (up to $3L$ single-nucleotide substitutions), folds the entire neighborhood in parallel across **Dual Grayskull (196 cores)**, and computes:
- **Base-Pair Distance** $d_{\text{bp}}(\phi_1, \phi_2) = |\mathcal{P}(\phi_1) \triangle \mathcal{P}(\phi_2)|$ (symmetric difference of base-pair sets)
- **Mutational Robustness ($\rho$):** Fraction of 1-mutants preserving $\phi(s)$ within strict or near-neutral base-pair distance ($d_{\text{bp}} \le 2$)
- **Structural Evolvability ($\epsilon$):** Count of distinct novel secondary structures discovered in $\mathcal{N}_1(s)$ divided by $|\mathcal{N}_1(s)|$
- **Mean Folding Sensitivity ($\langle \Delta\text{MFE} \rangle$):** Expected thermodynamic stability perturbation under random point mutation

### 4. Hordijk-Steel CAF & Irreducible RAF (`irrRAF`) + Vaidya Cooperative-vs-Selfish Race (Papers #2, #4, #8, #9)
- **CAF (Constructively Autocatalytic Food-generated):** Unlike RAF (which allows bootstrap cycles where catalyst $A$ and $B$ mutually synthesize each other), CAF requires every reaction to be catalyzed by a molecule *already* synthesized in a strictly earlier step from food $F$. Computing both `max_RAF` and `max_CAF` quantifies the exact **autocatalytic bootstrap gap** (`RAF - CAF`).
- **Irreducible RAF (`irrRAF`):** Iteratively tests removal of each reaction $r \in \text{maxRAF}$; if `maxRAF(R \ {r})` remains non-empty, $r$ is pruned until a minimal self-sustaining core remains where *every* remaining reaction is essential!
- **Vaidya et al. (2012) Cooperative vs. Selfish Kinetic Competition:** Competes a cross-catalytic cooperative cycle ($A \to B \to C \to A$, representing cooperative RNA fragment assembly) against isolated selfish self-replicators ($S_i \to S_i$) in a shared resource-limited pool on Grayskull Kernel #3, tracking **Cooperative Dominance Ratio** $\sum C_{\text{coop}} / \sum C_{\text{selfish}}$ over time!

### 5. Hot-Spring Protocell Wet-Dry Cycling, Templated Ligation & Product Inhibition (Paper #10)
`WetDry-Sim` v2.0 incorporates three physical mechanisms from Damer & Deamer (2020) and Rosenberger et al. (2021):
1. **Duplex Product Inhibition & Melting ($T_m$):** Sequences with excessively high GC content form hyper-stable duplexes with estimated melting temperature $T_m \approx 64.9 + 41 \cdot \frac{\text{GC} - 16.4/L}{1}$ (Marmur-Doty / Wallace proxy); if $T_m > T_{\text{dry}}$, template release stalls (`strand_release = sigmoid((T_dry - T_m)/6)`), preventing runaway 100%-GC deadlocks!
2. **Templated Cooperative Ligation:** During dry dehydration phases, rather than concatenating purely random fragments, candidate donors with high 3'-5' Watson-Crick complementarity to a bridging template in the same protocell ligate with boosted kinetic priority (Toyabe & Braun 2019 symmetry breaking).
3. **Multi-Vesicle Protocell Selection:** The polymer pool is partitioned into $V$ lipid vesicles (protocells); during wet rehydration, vesicles with superior encapsulated folded-ribozyme stability grow and divide while unstable vesicles lyse and return monomers to the communal hot-spring pool!
