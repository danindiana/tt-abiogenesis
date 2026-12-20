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

// Module 1 output: Secondary structure contact-map & folding statistics
struct FoldingResult {
    std::string seq_id;
    uint32_t    length = 0;
    double      temperature_k = TEMP_AMBIENT_K;
    double      mfe_kcal = 0.0;            // Nussinov/energy DP minimum free energy proxy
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

// Module 3 output: Kauffman RAF autocatalytic set dynamics & closure
struct AutocatalyticResult {
    uint32_t num_species = 0;
    uint32_t num_food = 0;
    double   catalysis_density = 0.0;
    uint32_t max_raf_size = 0;
    bool     has_self_sustaining_raf = false;
    double   final_total_biomass = 0.0;
    double   autocatalytic_amplification = 0.0; // final / initial biomass
    double   spectral_radius_proxy = 0.0;
    std::vector<double> biomass_trajectory;
    std::vector<double> diversity_trajectory;
    double   compute_ms = 0.0;
    std::string backend_name = "cpu";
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

// Module 5 output: Wet-Dry prebiotic evolutionary cycle snapshot & trajectory
struct WetDryCycleSnapshot {
    uint32_t cycle = 0;
    double   temperature_k = 0.0;
    double   mean_length = 0.0;
    double   mean_gc = 0.0;
    double   mean_mfe_kcal = 0.0;
    double   mean_paired_frac = 0.0;
    double   pop_entropy_bits = 0.0;
    double   top_motif_fraction = 0.0;
    double   mean_fitness = 0.0;
    uint32_t folded_ribozyme_candidates = 0;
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
