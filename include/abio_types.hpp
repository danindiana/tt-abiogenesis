#pragma once
// ============================================================================
// tt-abiogenesis — Core Data Structures, Biophysical Constants & Math Helpers
// Computational Origin-of-Life (Abiogenesis) Research Engine for Dual
// Tenstorrent Grayskull (e150 108c + e75 88c = 196 RISC-V Tensix Cores)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace abio {

// Tenstorrent Grayskull hardware tile geometry
static constexpr uint32_t TILE_SZ       = 32;
static constexpr uint32_t KMER3_DIM     = 64;   // 4^3 = 64  (2 tiles)
static constexpr uint32_t KMER4_DIM     = 256;  // 4^4 = 256 (8 tiles)
static constexpr uint32_t BASE_CHANNELS = 4;    // A=0, C=1, G=2, U/T=3

// Gas constant R in kcal / (mol * K)
static constexpr double GAS_CONST_R = 1.98720425864083e-3;

// Standard prebiotic reference temperatures (Kelvin)
static constexpr double TEMP_FREEZING_K    = 273.15;
static constexpr double TEMP_AMBIENT_K     = 298.15;
static constexpr double TEMP_WARM_POND_K   = 323.15;
static constexpr double TEMP_HYDROTHERMAL_K = 358.15;

// Minimum hairpin loop length (steric RNA/DNA constraint: j - i >= MIN_HAIRPIN_LOOP + 1)
static constexpr uint32_t MIN_HAIRPIN_LOOP = 3;

inline constexpr uint32_t align32(uint32_t n) {
    return (n == 0) ? TILE_SZ : ((n + TILE_SZ - 1u) / TILE_SZ) * TILE_SZ;
}

enum class PolymerKind : uint8_t {
    RNA = 0, // {A, C, G, U}, allows G-U wobble pairing
    DNA = 1, // {A, C, G, T}, canonical Watson-Crick A-T / G-C only
};

inline const char* polymer_kind_str(PolymerKind k) {
    return (k == PolymerKind::RNA) ? "RNA" : "DNA";
}

// Nucleotide encoding: 0=A, 1=C, 2=G, 3=U/T, 255=invalid/ambiguous
inline uint8_t char_to_base(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'U': case 'u':
        case 'T': case 't': return 3;
        default: return 255;
    }
}

inline char base_to_char(uint8_t b, PolymerKind kind = PolymerKind::RNA) {
    switch (b) {
        case 0: return 'A';
        case 1: return 'C';
        case 2: return 'G';
        case 3: return (kind == PolymerKind::RNA) ? 'U' : 'T';
        default: return 'N';
    }
}

inline uint8_t complement_base(uint8_t b) {
    switch (b) {
        case 0: return 3; // A <-> U/T
        case 1: return 2; // C <-> G
        case 2: return 1; // G <-> C
        case 3: return 0; // U/T <-> A
        default: return 255;
    }
}

// Base-pair free energy stability contribution (negative kcal/mol = favorable)
// Positive affinity score = -dG for matrix energy scoring
inline float base_pair_affinity(uint8_t b1, uint8_t b2, PolymerKind kind = PolymerKind::RNA) {
    if ((b1 == 1 && b2 == 2) || (b1 == 2 && b2 == 1)) return 3.0f; // G===C (3 H-bonds)
    if ((b1 == 0 && b2 == 3) || (b1 == 3 && b2 == 0)) return 2.0f; // A==U/T (2 H-bonds)
    if (kind == PolymerKind::RNA && ((b1 == 2 && b2 == 3) || (b1 == 3 && b2 == 2))) {
        return 1.0f; // G..U wobble pair (RNA only)
    }
    return 0.0f;
}

inline float base_pair_energy_kcal(uint8_t b1, uint8_t b2, PolymerKind kind = PolymerKind::RNA) {
    return -base_pair_affinity(b1, b2, kind);
}

// ============================================================================
// Turner 2004 (Mathews et al., PNAS 2004) Nearest-Neighbor Stacking Parameters
// Pair codes: 0=AU, 1=CG, 2=GC, 3=UA, 4=GU, 5=UG, -1=unpaired
// ============================================================================
inline int pair_type_idx(uint8_t b1, uint8_t b2, PolymerKind kind = PolymerKind::RNA) {
    if (b1 == 0 && b2 == 3) return 0; // A-U / A-T
    if (b1 == 1 && b2 == 2) return 1; // C-G
    if (b1 == 2 && b2 == 1) return 2; // G-C
    if (b1 == 3 && b2 == 0) return 3; // U-A / T-A
    if (kind == PolymerKind::RNA) {
        if (b1 == 2 && b2 == 3) return 4; // G-U wobble
        if (b1 == 3 && b2 == 2) return 5; // U-G wobble
    }
    return -1;
}

// Sequence- and temperature-dependent Turner 2004 stacking free energy dG(T) = dH - T * dS (kcal/mol)
// Negative values are stabilizing; outer pair (i, j) stacked over inner pair (i+1, j-1)
inline float turner_stack_dg_kcal(int p_out, int p_in, double temp_k) {
    if (p_out < 0 || p_out >= 6 || p_in < 0 || p_in >= 6) return 0.0f;
    if (!std::isfinite(temp_k) || temp_k <= 0.0) temp_k = TEMP_AMBIENT_K;
    const double T = std::clamp(temp_k, 250.0, 420.0);

    // Experimental Turner 2004 dH (kcal/mol) for 5'-(p_out)-(p_in)-3' / 3'-(p_out')-(p_in')-5'
    static constexpr double kDH[6][6] = {
        //  AU      CG      GC      UA      GU      UG
        { -6.82, -11.40, -10.48,  -9.38,  -3.21,  -8.81 }, // AU
        {-10.44, -13.39, -10.64, -10.48,  -5.61, -12.11 }, // CG
        {-12.44, -14.88, -13.39, -11.40,  -8.33, -12.59 }, // GC
        { -7.69, -12.44, -10.44,  -6.82,  -6.99, -12.83 }, // UA
        {-12.83, -12.59, -12.11,  -8.81, -13.47, -14.59 }, // GU
        { -6.99,  -8.33,  -5.61,  -3.21,  -9.26, -13.47 }, // UG
    };
    // Experimental Turner 2004 dS (cal / (mol * K)) -> multiply by 1e-3 for kcal / (mol * K)
    static constexpr double kDS[6][6] = {
        //  AU      CG      GC      UA      GU      UG
        {-19.0,  -29.5,  -27.1,  -26.7,   -8.6,  -24.0 }, // AU
        {-26.9,  -32.7,  -26.7,  -27.1,  -13.5,  -32.2 }, // CG
        {-32.5,  -36.9,  -32.7,  -29.5,  -21.9,  -32.5 }, // GC
        {-20.5,  -32.5,  -26.9,  -19.0,  -19.3,  -37.3 }, // UA
        {-37.3,  -32.5,  -32.2,  -24.0,  -44.9,  -51.2 }, // GU
        {-19.3,  -21.9,  -13.5,   -8.6,  -30.8,  -44.9 }, // UG
    };

    double dg = kDH[p_out][p_in] - T * (kDS[p_out][p_in] * 1e-3);
    // Clamp physically so extreme temperatures don't produce pathological positive stacking rewards
    return static_cast<float>(std::clamp(dg, -5.5, 1.5));
}

// Zuker & Stiegler (1981) / Turner (2004) Hairpin Loop Initiation Penalty (kcal/mol, positive = destabilizing)
inline float hairpin_loop_dg_kcal(uint32_t loop_len, double temp_k) {
    if (loop_len < MIN_HAIRPIN_LOOP) return 100.0f;
    if (!std::isfinite(temp_k) || temp_k <= 0.0) temp_k = TEMP_AMBIENT_K;
    const double T = std::clamp(temp_k, 250.0, 420.0);
    // Reference hairpin initiation dG at 310.15 K (lengths 3..9)
    static constexpr double kHP310[10] = { 100.0, 100.0, 100.0, 5.4, 5.6, 5.7, 5.4, 6.0, 5.5, 6.4 };
    double dg310 = (loop_len <= 9)
        ? kHP310[loop_len]
        : (kHP310[9] + 1.75 * GAS_CONST_R * 310.15 * std::log(static_cast<double>(loop_len) / 9.0));
    // Entropic loop penalty scales linearly with T
    return static_cast<float>(dg310 * (T / 310.15));
}

// Canonical GNRA tetraloop stabilization bonus (-2.2 kcal/mol at 310K; e.g., GAAA, GAGA, GGAA, GUGA)
inline float gnra_tetraloop_bonus(const std::vector<uint8_t>& b, uint32_t i, uint32_t j) {
    if (j != i + 5 || j >= b.size()) return 0.0f;
    // Loop positions are i+1, i+2, i+3, i+4: G - N - R(A|G) - A
    if (b[i + 1] == 2 && (b[i + 3] == 0 || b[i + 3] == 2) && b[i + 4] == 0) {
        return -2.2f;
    }
    return 0.0f;
}

// Marmur-Doty / Wallace duplex melting temperature proxy T_m (Celsius) for product inhibition
inline double estimate_duplex_tm_c(double gc_frac, size_t len) {
    if (len == 0) return 0.0;
    double l = static_cast<double>(std::max<size_t>(len, 6));
    // Short oligo Wallace rule smoothly blended into Marmur-Doty salt-adjusted T_m
    double tm = 64.9 + 41.0 * (gc_frac - 16.4 / l);
    return std::clamp(tm, 10.0, 105.0);
}

// Deterministic fast PRNG (SplitMix64) for reproducible scientific simulations
struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed = 0x9E3779B97F4A7C15ULL) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    uint32_t uniform_u32(uint32_t bound) {
        if (bound == 0) return 0;
        return static_cast<uint32_t>(next_u64() % bound);
    }

    double normal01() {
        double u1 = std::max(uniform01(), 1e-12);
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// Resolve user seed: 0 -> draw fresh non-deterministic OS entropy; nonzero -> deterministic reproducible seed
inline uint64_t resolve_seed(uint64_t seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    return (s == 0) ? 0x9E3779B97F4A7C15ULL : s;
}

// Represents a single DNA or RNA polymer sequence
struct SequenceRecord {
    std::string          id;
    std::string          description;
    PolymerKind          kind = PolymerKind::RNA;
    std::vector<uint8_t> bases; // values in {0, 1, 2, 3}

    size_t length() const { return bases.size(); }

    std::string to_string() const {
        std::string s;
        s.reserve(bases.size());
        for (uint8_t b : bases) s.push_back(base_to_char(b, kind));
        return s;
    }

    double gc_content() const {
        if (bases.empty()) return 0.0;
        size_t gc = 0;
        for (uint8_t b : bases) {
            if (b == 1 || b == 2) ++gc;
        }
        return static_cast<double>(gc) / static_cast<double>(bases.size());
    }

    double shannon_entropy_bits() const {
        if (bases.empty()) return 0.0;
        std::array<size_t, 4> cnt{0, 0, 0, 0};
        for (uint8_t b : bases) {
            if (b < 4) cnt[b]++;
        }
        double h = 0.0;
        double n = static_cast<double>(bases.size());
        for (size_t c : cnt) {
            if (c > 0) {
                double p = static_cast<double>(c) / n;
                h -= p * std::log2(p);
            }
        }
        return h; // max 2.0 bits for 4-letter alphabet
    }

    double purine_fraction() const {
        if (bases.empty()) return 0.0;
        size_t pur = 0;
        for (uint8_t b : bases) {
            if (b == 0 || b == 2) ++pur; // A or G
        }
        return static_cast<double>(pur) / static_cast<double>(bases.size());
    }
};

// Module 1 output: Secondary structure contact-map, Turner/Zuker folding & McCaskill partition stats
struct FoldingResult {
    std::string seq_id;
    uint32_t    length = 0;
    double      temperature_k = TEMP_AMBIENT_K;
    double      mfe_kcal = 0.0;            // Turner/Zuker nearest-neighbor MFE (kcal/mol)
    double      ensemble_fe_kcal = 0.0;    // McCaskill (1990) equilibrium ensemble dG = -RT ln Q
    double      mfe_probability = 0.0;     // Boltzmann probability of MFE state in ensemble
    double      ensemble_defect_kcal = 0.0;// dG_MFE - dG_ens (thermodynamic fold sharpness)
    double      melting_temp_c = 0.0;      // Estimated duplex melting temperature T_m (C)
    uint32_t    paired_bases = 0;
    double      paired_fraction = 0.0;
    uint32_t    stem_loop_count = 0;
    double      boltzmann_partition_sum = 0.0;
    double      contact_energy_density = 0.0;
    std::string dot_bracket;               // Secondary structure in dot-bracket notation
};

// Module 2 output: Eigen Quasispecies trajectory & error threshold result
struct QuasispeciesPoint {
    double   mutation_rate = 0.0;
    double   master_fraction = 0.0;
    double   mean_fitness = 0.0;
    double   shannon_diversity = 0.0;
    double   mean_hamming_from_master = 0.0;
    uint32_t generations_run = 0;
    bool     error_catastrophe = false;
};

struct QuasispeciesSweepResult {
    uint32_t num_genotypes = 0;
    uint32_t seq_length = 0;
    double   theoretical_error_threshold = 0.0; // ln(sigma) / L
    double   empirical_error_threshold = 0.0;
    double   master_superiority_sigma = 0.0;
    std::vector<QuasispeciesPoint> curve;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 3 output: Kauffman RAF / CAF / irrRAF autocatalytic set dynamics & closure
struct AutocatalyticResult {
    uint32_t num_species = 0;
    uint32_t num_food = 0;
    double   catalysis_density = 0.0;
    uint32_t max_raf_size = 0;
    uint32_t max_caf_size = 0;             // Hordijk-Steel (2004) Constructively Autocatalytic Food-generated
    uint32_t irr_raf_size = 0;             // Minimal Irreducible RAF core size
    bool     has_self_sustaining_raf = false;
    double   final_total_biomass = 0.0;
    double   autocatalytic_amplification = 0.0; // final / initial biomass
    double   spectral_radius_proxy = 0.0;
    std::vector<double> biomass_trajectory;
    std::vector<double> diversity_trajectory;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 3B output: Eigen-Schuster (1977) Hypercycle / Vaidya et al. (2012) Coop-vs-Selfish Race
struct CoopVsSelfishResult {
    uint32_t steps = 0;
    uint32_t coop_species = 0;
    uint32_t selfish_species = 0;
    double   final_coop_biomass = 0.0;
    double   final_selfish_biomass = 0.0;
    double   coop_advantage_ratio = 0.0;   // final_coop / max(final_selfish, eps)
    std::vector<double> coop_trajectory;
    std::vector<double> selfish_trajectory;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 6 output: Schuster et al. (1994) RNA Genotype-Phenotype Neutral Network Analysis
struct NeutralNetworkResult {
    std::string focal_id;
    std::string focal_seq;
    std::string focal_dot_bracket;
    double      focal_mfe_kcal = 0.0;
    double      focal_mfe_prob = 0.0;
    uint32_t    neighbors_evaluated = 0;
    uint32_t    strict_neutral_count = 0;  // d_bp == 0
    uint32_t    near_neutral_count = 0;    // d_bp <= 2
    double      mutational_robustness = 0.0; // near_neutral / neighbors
    uint32_t    unique_structures = 0;
    double      structural_evolvability = 0.0; // unique_structures / neighbors
    double      mean_bp_distance = 0.0;
    double      mean_delta_mfe_kcal = 0.0;
    double      compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Unified Evolutionary Search / Simulated-Annealing / Neutral-Walk Result (all 6 experiments)
struct EvoSearchResult {
    std::string experiment;
    uint32_t    generations = 0;
    uint64_t    seed_used = 0;
    double      initial_score = 0.0;
    double      best_score = 0.0;
    double      improvement_delta = 0.0;
    std::string metric_label;
    std::string best_summary;
    std::string best_sequence;
    std::string best_dot_bracket;
    std::vector<double> score_trajectory;
    double      compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 7 output: Monte-Carlo Randomized Ensemble Simulation Report (any of the 6 experiments)
enum class ExperimentTarget : uint8_t {
    Fold         = 0,
    Quasispecies = 1,
    Raf          = 2,
    CoopRace     = 3,
    Homology     = 4,
    WetDry       = 5,
    NeutralNet   = 6,
};

inline const char* experiment_target_name(ExperimentTarget t) {
    switch (t) {
        case ExperimentTarget::Fold:         return "fold";
        case ExperimentTarget::Quasispecies: return "quasispecies";
        case ExperimentTarget::Raf:          return "raf";
        case ExperimentTarget::CoopRace:     return "coop";
        case ExperimentTarget::Homology:     return "homology";
        case ExperimentTarget::WetDry:       return "wetdry";
        case ExperimentTarget::NeutralNet:   return "neutral-net";
    }
    return "fold";
}

struct MonteCarloReport {
    std::string experiment;
    std::string metric_name;
    std::string phase_criterion;
    uint32_t    trials = 0;
    uint64_t    base_seed = 0;
    double      mean = 0.0;
    double      std_dev = 0.0;
    double      ci95_low = 0.0;
    double      ci95_high = 0.0;
    double      min_val = 0.0;
    double      p05 = 0.0;
    double      median = 0.0;
    double      p95 = 0.0;
    double      max_val = 0.0;
    double      phase_transition_prob = 0.0; // fraction of trials crossing biophysical threshold
    std::vector<double>   samples;
    std::vector<uint32_t> hist_counts;       // 10-bin histogram for TUI BarChart
    double      compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 8 output: Tenstorrent Silicon DNA Throughput at Hardware Saturation
struct DnaSatRampPoint {
    uint32_t batch_n = 0;
    uint64_t dna_pairs = 0;
    double   compute_ms = 0.0;
    double   mpairs_per_sec = 0.0;
    double   gbp_pairs_per_sec = 0.0;
    double   gflops = 0.0;
};

struct DnaSatWorkloadRow {
    std::string workload;
    std::string unit_label;
    uint32_t    batch_n = 0;
    double      primary_rate = 0.0;
    double      gbp_per_sec = 0.0;
    double      gflops = 0.0;
    double      latency_ms = 0.0;
    double      rate_per_watt = 0.0;
};

struct DnaSatDeviceBar {
    std::string device_label;
    uint32_t    cores = 0;
    double      peak_mpairs_s = 0.0;
    double      peak_gbp_s = 0.0;
    double      peak_gflops = 0.0;
    double      power_w = 0.0;
    double      temp_c = 0.0;
    double      aiclk_mhz = 0.0;
    double      speedup_vs_cpu = 1.0;
};

struct DnaSaturationReport {
    std::string backend_name = "cpu";
    std::string source_label = "synthetic";
    uint32_t    dna_length = 64;
    uint32_t    burst_iters = 6;
    double      total_ms = 0.0;
    double      peak_mpairs_per_sec = 0.0;
    double      peak_gbp_pairs_per_sec = 0.0;
    double      peak_tflops = 0.0;
    double      peak_dna_fold_kseq_s = 0.0;
    double      dual_scaling_efficiency = 0.0;
    double      saturation_ratio = 0.0;
    double      combined_power_w = 0.0;
    double      mpairs_per_watt = 0.0;
    double      card0_load_temp_c = 0.0;
    double      card0_load_power_w = 0.0;
    double      card0_load_aiclk_mhz = 0.0;
    double      card1_load_temp_c = 0.0;
    double      card1_load_power_w = 0.0;
    double      card1_load_aiclk_mhz = 0.0;
    uint64_t    aer_errors = 0;
    std::vector<DnaSatRampPoint>   ramp;
    std::vector<DnaSatWorkloadRow> workloads;
    std::vector<DnaSatDeviceBar>   devices;
};

struct DnaBurnInTick {
    std::string backend_name = "cpu";
    std::string source_label = "synthetic";
    uint32_t    batch_n = 0;
    uint32_t    dna_length = 64;
    uint32_t    burst_iters = 4;
    uint64_t    pairs_processed = 0;
    double      elapsed_ms = 0.0;
    double      mpairs_4mer_s = 0.0;
    double      mpairs_hamming_s = 0.0;
    double      gbp_pairs_s = 0.0;
    double      tflops = 0.0;
    double      card0_temp_c = 0.0;
    double      card0_power_w = 0.0;
    double      card0_aiclk_mhz = 0.0;
    double      card1_temp_c = 0.0;
    double      card1_power_w = 0.0;
    double      card1_aiclk_mhz = 0.0;
    double      total_power_w = 0.0;
    double      mpairs_per_watt = 0.0;
    uint64_t    aer_errors = 0;
};

// Module 4 output: Pairwise k-mer homology + Smith-Waterman local alignment
struct HomologyHit {
    uint32_t    seq_a = 0;
    uint32_t    seq_b = 0;
    std::string id_a;
    std::string id_b;
    float       kmer_cosine = 0.0f;
    int32_t     sw_score = 0;        // Exact Smith-Waterman local alignment score
    uint32_t    sw_align_len = 0;
    double      sw_identity = 0.0;
};

struct HomologySearchResult {
    uint32_t num_sequences = 0;
    uint32_t kmer_k = 3;
    uint32_t total_pairs_evaluated = 0;
    uint32_t pairs_above_threshold = 0;
    double   mean_pairwise_similarity = 0.0;
    uint32_t motif_hits_hammerhead = 0;
    uint32_t motif_hits_trna_tloop = 0;
    uint32_t motif_hits_polypurine = 0;
    std::vector<HomologyHit> top_hits;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Module 5 output: Wet-Dry prebiotic evolutionary cycle snapshot (Damer & Deamer 2020 + Rosenberger 2021)
struct WetDryCycleSnapshot {
    uint32_t cycle = 0;
    double   temperature_k = 0.0;
    double   mean_length = 0.0;
    double   length_std_dev = 0.0;         // Spread / bimodality indicator
    double   mean_gc = 0.0;
    double   mean_mfe_kcal = 0.0;
    double   mean_paired_frac = 0.0;
    double   mean_tm_c = 0.0;              // Duplex melting temperature (product inhibition)
    double   strand_release_eff = 0.0;     // Mean fraction escaping duplex product inhibition
    double   symmetry_breaking_idx = 0.0;  // |purine_frac - 0.5| * 2 strand bias index
    double   pop_entropy_bits = 0.0;
    double   top_motif_fraction = 0.0;
    double   mean_fitness = 0.0;
    uint32_t folded_ribozyme_candidates = 0;
    uint32_t active_protocells = 0;        // Surviving lipid vesicle compartments
};

struct WetDryEvolutionResult {
    uint32_t population_size = 0;
    uint32_t total_cycles = 0;
    double   hydrolysis_rate = 0.0;
    double   ligation_rate = 0.0;
    double   mutation_rate = 0.0;
    double   wet_temp_k = 0.0;
    double   dry_temp_k = 0.0;
    std::vector<WetDryCycleSnapshot> history;
    std::string best_sequence_id;
    std::string best_sequence;
    std::string best_dot_bracket;
    double   best_mfe_kcal = 0.0;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
};

// Statistical parity helper: Pearson Correlation Coefficient (PCC)
inline double compute_pcc(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double mean_a = 0.0, mean_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 0.0;
        mean_a += a[i];
        mean_b += b[i];
    }
    mean_a /= static_cast<double>(n);
    mean_b /= static_cast<double>(n);

    double num = 0.0, den_a = 0.0, den_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double da = a[i] - mean_a;
        double db = b[i] - mean_b;
        num   += da * db;
        den_a += da * da;
        den_b += db * db;
    }
    if (den_a < 1e-18 && den_b < 1e-18) return 1.0; // both constant equal vectors
    if (den_a < 1e-18 || den_b < 1e-18) return 0.0;
    return num / std::sqrt(den_a * den_b);
}

inline double compute_rmse(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double sse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sse += d * d;
    }
    return std::sqrt(sse / static_cast<double>(n));
}

inline double compute_max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

} // namespace abio
