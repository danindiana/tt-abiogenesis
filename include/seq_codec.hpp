#pragma once
// ============================================================================
// tt-abiogenesis — DNA/RNA Sequence Codec, FASTA I/O & Prebiotic Pool Synth
//   - Hardened FASTA parser (handles CRLF, IUPAC ambiguity codes, whitespace,
//     empty lines, malformed headers, deterministic sanitization)
//   - Synthetic prebiotic oligomer pool generator (hydrothermal GC-biased,
//     random uniform, proto-tRNA stem-loop hairpins, hammerhead-like catalytic
//     motifs, complementary autocatalytic pairs)
//   - Tenstorrent 32x32 Tile Encoders:
//       * One-hot 4-channel sequence encoding (padded to 32-multiple cols)
//       * 3-mer (64-D) and 4-mer (256-D) L2-normalized spectral matrices
//       * Watson-Crick + GU wobble affinity matrix (32x32 tile)
// ============================================================================

#include "abio_types.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace abio {

struct FastaParseStats {
    size_t records_loaded = 0;
    size_t empty_records_skipped = 0;
    size_t ambiguous_bases_resolved = 0;
    size_t invalid_chars_skipped = 0;
    size_t t_bases_seen = 0;
    size_t u_bases_seen = 0;
};

// Resolve IUPAC degenerate nucleotide codes deterministically (optional fallback)
inline uint8_t resolve_iupac_base(char c, Rng64& rng, bool& was_ambiguous) {
    was_ambiguous = false;
    uint8_t exact = char_to_base(c);
    if (exact < 4) return exact;

    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    was_ambiguous = true;
    switch (u) {
        case 'R': return (rng.next_u64() & 1) ? 0 : 2; // A or G (purine)
        case 'Y': return (rng.next_u64() & 1) ? 1 : 3; // C or U/T (pyrimidine)
        case 'S': return (rng.next_u64() & 1) ? 1 : 2; // G or C (strong)
        case 'W': return (rng.next_u64() & 1) ? 0 : 3; // A or U/T (weak)
        case 'K': return (rng.next_u64() & 1) ? 2 : 3; // G or U/T (keto)
        case 'M': return (rng.next_u64() & 1) ? 0 : 1; // A or C (amino)
        case 'B': { uint32_t r = rng.uniform_u32(3); return static_cast<uint8_t>(r + 1); } // C,G,U
        case 'D': { static constexpr uint8_t d[3] = {0, 2, 3}; return d[rng.uniform_u32(3)]; }
        case 'H': { static constexpr uint8_t h[3] = {0, 1, 3}; return h[rng.uniform_u32(3)]; }
        case 'V': return static_cast<uint8_t>(rng.uniform_u32(3)); // A,C,G
        case 'N': return static_cast<uint8_t>(rng.uniform_u32(4)); // any
        default:
            was_ambiguous = false;
            return 255; // non-IUPAC garbage
    }
}

inline std::vector<SequenceRecord> parse_fasta_string(
    const std::string& text,
    PolymerKind default_kind = PolymerKind::RNA,
    bool resolve_ambiguous = true,
    uint64_t seed = 42,
    FastaParseStats* stats = nullptr,
    size_t max_seq_len = 65536)
{
    std::vector<SequenceRecord> out;
    Rng64 rng(seed);
    FastaParseStats st;

    SequenceRecord cur;
    bool in_record = false;
    size_t cur_t = 0, cur_u = 0;

    auto flush_cur = [&]() {
        if (!in_record) return;
        if (cur.bases.empty()) {
            st.empty_records_skipped++;
        } else {
            if (cur_t > 0 && cur_u == 0) cur.kind = PolymerKind::DNA;
            else if (cur_u > 0 && cur_t == 0) cur.kind = PolymerKind::RNA;
            else cur.kind = default_kind;
            out.push_back(std::move(cur));
            st.records_loaded++;
        }
        cur = SequenceRecord{};
        cur_t = 0;
        cur_u = 0;
        in_record = false;
    };

    std::istringstream iss(text);
    std::string line;
    size_t anon_idx = 0;

    while (std::getline(iss, line)) {
        // Strip trailing CR / whitespace
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        if (line.empty()) continue;
        if (line[0] == ';') continue; // Legacy FASTA comment line

        if (line[0] == '>') {
            flush_cur();
            in_record = true;
            std::string hdr = line.substr(1);
            size_t first_non_ws = hdr.find_first_not_of(" \t");
            if (first_non_ws == std::string::npos) {
                cur.id = "seq_" + std::to_string(++anon_idx);
            } else {
                hdr = hdr.substr(first_non_ws);
                size_t sp = hdr.find_first_of(" \t");
                if (sp == std::string::npos) {
                    cur.id = hdr;
                } else {
                    cur.id = hdr.substr(0, sp);
                    cur.description = hdr.substr(sp + 1);
                }
            }
            cur.kind = default_kind;
            continue;
        }

        // Sequence data line (even if headerless raw sequence)
        if (!in_record) {
            in_record = true;
            cur.id = "seq_" + std::to_string(++anon_idx);
            cur.kind = default_kind;
        }

        for (char c : line) {
            if (c == ' ' || c == '\t' || c == '-' || c == '.') continue;
            if (cur.bases.size() >= max_seq_len) break;
            if (c == 'T' || c == 't') { cur_t++; st.t_bases_seen++; }
            if (c == 'U' || c == 'u') { cur_u++; st.u_bases_seen++; }

            uint8_t b = char_to_base(c);
            if (b < 4) {
                cur.bases.push_back(b);
            } else if (resolve_ambiguous) {
                bool amb = false;
                uint8_t rb = resolve_iupac_base(c, rng, amb);
                if (rb < 4) {
                    cur.bases.push_back(rb);
                    if (amb) st.ambiguous_bases_resolved++;
                } else {
                    st.invalid_chars_skipped++;
                }
            } else {
                st.invalid_chars_skipped++;
            }
        }
    }
    flush_cur();

    if (stats) *stats = st;
    return out;
}

inline std::vector<SequenceRecord> load_fasta_file(
    const std::string& path,
    PolymerKind default_kind = PolymerKind::RNA,
    bool resolve_ambiguous = true,
    uint64_t seed = 42,
    FastaParseStats* stats = nullptr)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open FASTA file: " + path);
    std::ostringstream oss;
    oss << f.rdbuf();
    return parse_fasta_string(oss.str(), default_kind, resolve_ambiguous, seed, stats);
}

inline void save_fasta_file(const std::string& path, const std::vector<SequenceRecord>& seqs,
                            size_t line_wrap = 80) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write FASTA file: " + path);
    for (const auto& r : seqs) {
        f << '>' << r.id;
        if (!r.description.empty()) f << ' ' << r.description;
        f << '\n';
        std::string s = r.to_string();
        for (size_t i = 0; i < s.size(); i += line_wrap) {
            f << s.substr(i, std::min(line_wrap, s.size() - i)) << '\n';
        }
    }
}

inline SequenceRecord make_sequence_from_str(const std::string& id, const std::string& seq_str,
                                             PolymerKind kind = PolymerKind::RNA,
                                             const std::string& desc = "") {
    SequenceRecord rec;
    rec.id = id;
    rec.description = desc;
    rec.kind = kind;
    rec.bases.reserve(seq_str.size());
    for (char c : seq_str) {
        uint8_t b = char_to_base(c);
        if (b < 4) rec.bases.push_back(b);
    }
    return rec;
}

inline std::vector<uint8_t> reverse_complement(const std::vector<uint8_t>& bases) {
    std::vector<uint8_t> rc(bases.size());
    for (size_t i = 0; i < bases.size(); ++i) {
        rc[bases.size() - 1 - i] = complement_base(bases[i]);
    }
    return rc;
}

inline uint32_t hamming_distance(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t m = std::min(a.size(), b.size());
    uint32_t d = static_cast<uint32_t>(std::max(a.size(), b.size()) - m);
    for (size_t i = 0; i < m; ++i) {
        if (a[i] != b[i]) ++d;
    }
    return d;
}

// Prebiotic sequence pool archetype
enum class PrebioticPoolType {
    RandomUniform,       // Equal 25% A,C,G,U/T primordial soup
    HydrothermalGCRich,  // High GC (68%) thermophilic vent stabilization pool
    ProtoRibozymePool,   // Enriched with proto-tRNA minihelices, hairpins & hammerhead-like stems
    AutocatalyticPairs,  // Contains mutually complementary templated oligomer families
    MixedPrebioticSoup,  // Realistic mixture of all 4 prebiotic regimes
};

inline uint8_t sample_base_with_gc(Rng64& rng, double gc_prob) {
    double u = rng.uniform01();
    if (u < gc_prob) {
        return (rng.next_u64() & 1) ? 1 : 2; // C or G
    }
    return (rng.next_u64() & 1) ? 0 : 3; // A or U/T
}

// Construct a synthetic stem-loop hairpin oligomer of target length
inline std::vector<uint8_t> generate_hairpin_oligomer(Rng64& rng, uint32_t length, double gc_prob = 0.62) {
    if (length < 12) {
        std::vector<uint8_t> v(length);
        for (uint32_t i = 0; i < length; ++i) v[i] = sample_base_with_gc(rng, gc_prob);
        return v;
    }
    std::vector<uint8_t> seq(length);
    for (uint32_t i = 0; i < length; ++i) seq[i] = sample_base_with_gc(rng, gc_prob);

    // Plant one or two complementary stems separated by a 4-6 nt tetraloop (GNRA-like)
    uint32_t stem_len = std::min<uint32_t>(length / 3, 14);
    uint32_t loop_len = 4 + rng.uniform_u32(3); // 4..6 nt
    if (2 * stem_len + loop_len <= length) {
        uint32_t start = rng.uniform_u32(length - (2 * stem_len + loop_len) + 1);
        for (uint32_t k = 0; k < stem_len; ++k) {
            uint8_t b = sample_base_with_gc(rng, std::min(0.85, gc_prob + 0.15));
            seq[start + k] = b;
            // 90% Watson-Crick, 10% GU wobble or point mismatch
            uint8_t comp = complement_base(b);
            if (rng.uniform01() < 0.08 && (b == 2 || b == 3)) comp = (b == 2) ? 3 : 2;
            seq[start + 2 * stem_len + loop_len - 1 - k] = comp;
        }
        // Canonical stable GNRA tetraloop (e.g. GAAA or GUGA)
        uint32_t lp = start + stem_len;
        seq[lp]     = 2; // G
        seq[lp + 1] = (rng.next_u64() & 1) ? 0 : 3; // A or U
        seq[lp + 2] = (rng.next_u64() & 1) ? 0 : 2; // A or G (purine)
        seq[lp + 3] = 0; // A
    }
    return seq;
}

inline std::vector<SequenceRecord> generate_prebiotic_pool(
    uint32_t count,
    uint32_t seq_length,
    PrebioticPoolType pool_type = PrebioticPoolType::MixedPrebioticSoup,
    PolymerKind kind = PolymerKind::RNA,
    uint64_t seed = 20261219)
{
    Rng64 rng(seed);
    std::vector<SequenceRecord> pool;
    pool.reserve(count);

    // Conserved prebiotic catalytic / structural motifs (purely theoretical / ancient tRNA & hammerhead core)
    static const std::vector<uint8_t> kHammerheadCore = {1, 3, 2, 0, 3, 2, 0};     // CUGAUGA
    static const std::vector<uint8_t> kTRNATLoop      = {2, 3, 3, 1, 2, 0, 0};     // GUUCGAA
    static const std::vector<uint8_t> kPolyPurine     = {2, 0, 2, 0, 2, 0, 0, 2};  // GAGAGAAG

    // Generate 8 ancestral proto-templates for AutocatalyticPairs / Mixed pools
    std::vector<std::vector<uint8_t>> ancestors;
    for (int a = 0; a < 8; ++a) {
        ancestors.push_back(generate_hairpin_oligomer(rng, seq_length, 0.60));
    }

    for (uint32_t i = 0; i < count; ++i) {
        SequenceRecord rec;
        rec.kind = kind;

        PrebioticPoolType effective = pool_type;
        if (pool_type == PrebioticPoolType::MixedPrebioticSoup) {
            uint32_t bucket = i % 4;
            if (bucket == 0) effective = PrebioticPoolType::RandomUniform;
            else if (bucket == 1) effective = PrebioticPoolType::HydrothermalGCRich;
            else if (bucket == 2) effective = PrebioticPoolType::ProtoRibozymePool;
            else effective = PrebioticPoolType::AutocatalyticPairs;
        }

        switch (effective) {
            case PrebioticPoolType::RandomUniform: {
                rec.id = "rand_" + std::to_string(i);
                rec.description = "uniform_prebiotic_pool";
                rec.bases.resize(seq_length);
                for (uint32_t p = 0; p < seq_length; ++p) rec.bases[p] = static_cast<uint8_t>(rng.uniform_u32(4));
                break;
            }
            case PrebioticPoolType::HydrothermalGCRich: {
                rec.id = "vent_gc_" + std::to_string(i);
                rec.description = "hydrothermal_gc_stabilized";
                rec.bases.resize(seq_length);
                for (uint32_t p = 0; p < seq_length; ++p) rec.bases[p] = sample_base_with_gc(rng, 0.68);
                break;
            }
            case PrebioticPoolType::ProtoRibozymePool: {
                rec.id = "ribo_" + std::to_string(i);
                rec.description = "proto_ribozyme_hairpin";
                rec.bases = generate_hairpin_oligomer(rng, seq_length, 0.60);
                // Embed canonical ancestral structural motif if length allows
                const auto& motif = (i % 3 == 0) ? kHammerheadCore
                                  : (i % 3 == 1) ? kTRNATLoop : kPolyPurine;
                if (seq_length > motif.size() + 4) {
                    uint32_t pos = rng.uniform_u32(seq_length - static_cast<uint32_t>(motif.size()));
                    for (size_t m = 0; m < motif.size(); ++m) rec.bases[pos + m] = motif[m];
                }
                break;
            }
            case PrebioticPoolType::AutocatalyticPairs:
            default: {
                rec.id = "autocat_" + std::to_string(i);
                rec.description = "templated_autocatalytic_family";
                const auto& anc = ancestors[i % ancestors.size()];
                rec.bases = (i % 2 == 0) ? anc : reverse_complement(anc);
                // Apply 5-12% copying mutation noise
                double mu = 0.05 + 0.07 * rng.uniform01();
                for (uint32_t p = 0; p < seq_length; ++p) {
                    if (rng.uniform01() < mu) {
                        rec.bases[p] = static_cast<uint8_t>((rec.bases[p] + 1 + rng.uniform_u32(3)) & 3u);
                    }
                }
                break;
            }
        }
        pool.push_back(std::move(rec));
    }
    return pool;
}

// ============================================================================
// Tenstorrent 32x32 Tile Matrix Encoders
// ============================================================================

// Encode a single sequence of length L into a 32-aligned one-hot matrix E: [L_pad x 32]
// Columns 0..3 hold one-hot {A, C, G, U/T}; columns 4..31 are 0.
inline std::vector<float> encode_onehot_tile_padded(const SequenceRecord& seq, uint32_t& L_pad) {
    L_pad = align32(static_cast<uint32_t>(seq.bases.size()));
    std::vector<float> E(static_cast<size_t>(L_pad) * TILE_SZ, 0.0f);
    for (size_t i = 0; i < seq.bases.size(); ++i) {
        if (seq.bases[i] < 4) {
            E[i * TILE_SZ + seq.bases[i]] = 1.0f;
        }
    }
    return E;
}

// Build 32x32 Watson-Crick + GU wobble base-pairing affinity matrix W_bp
// Top-left 4x4 block holds base_pair_affinity(b1, b2, kind); rest is 0.
inline std::vector<float> build_basepair_affinity_tile(PolymerKind kind = PolymerKind::RNA) {
    std::vector<float> W(TILE_SZ * TILE_SZ, 0.0f);
    for (uint8_t b1 = 0; b1 < 4; ++b1) {
        for (uint8_t b2 = 0; b2 < 4; ++b2) {
            W[b1 * TILE_SZ + b2] = base_pair_affinity(b1, b2, kind);
        }
    }
    return W;
}

// Build hairpin steric mask M_hairpin: [L_pad x L_pad]
// M(i, j) = 1.0 if i < L, j < L, and |i - j| > MIN_HAIRPIN_LOOP, else 0.0
inline std::vector<float> build_hairpin_mask(uint32_t L, uint32_t L_pad) {
    std::vector<float> M(static_cast<size_t>(L_pad) * L_pad, 0.0f);
    for (uint32_t i = 0; i < L; ++i) {
        for (uint32_t j = 0; j < L; ++j) {
            uint32_t dist = (i > j) ? (i - j) : (j - i);
            if (dist > MIN_HAIRPIN_LOOP) {
                M[static_cast<size_t>(i) * L_pad + j] = 1.0f;
            }
        }
    }
    return M;
}

// Encode a batch of N sequences into L2-normalized k-mer spectrum matrix [N_pad x D]
// k=3 -> D=64 (2 tiles), k=4 -> D=256 (8 tiles)
inline std::vector<float> encode_kmer_spectrum_matrix(
    const std::vector<SequenceRecord>& seqs,
    uint32_t k,
    uint32_t& N_pad,
    uint32_t& D_dim)
{
    if (k != 3 && k != 4) {
        throw std::invalid_argument("k-mer length must be 3 (64-D) or 4 (256-D)");
    }
    D_dim = (k == 3) ? KMER3_DIM : KMER4_DIM;
    N_pad = align32(static_cast<uint32_t>(seqs.size()));
    std::vector<float> X(static_cast<size_t>(N_pad) * D_dim, 0.0f);

    const uint32_t mask = D_dim - 1u;
    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto& b = seqs[i].bases;
        if (b.size() < k) continue;
        float* row = &X[i * D_dim];

        uint32_t idx = 0;
        for (uint32_t p = 0; p < k - 1; ++p) {
            idx = ((idx << 2) | (b[p] & 3u)) & mask;
        }
        for (size_t p = k - 1; p < b.size(); ++p) {
            idx = ((idx << 2) | (b[p] & 3u)) & mask;
            row[idx] += 1.0f;
        }

        // L2 normalize row so dot product S = X * X^T equals exact cosine similarity!
        double norm2 = 0.0;
        for (uint32_t d = 0; d < D_dim; ++d) norm2 += static_cast<double>(row[d]) * row[d];
        if (norm2 > 1e-12) {
            float inv = static_cast<float>(1.0 / std::sqrt(norm2));
            for (uint32_t d = 0; d < D_dim; ++d) row[d] *= inv;
        }
    }
    return X;
}

// Encode N fixed-length sequences into one-hot flat matrix [N_pad x D_pad] where D_pad = align32(4 * L)
// Used for fast exact Hamming distance via Tensix matmul: matches = S * S^T, d_H = L - matches
inline std::vector<float> encode_batch_onehot_flat(
    const std::vector<SequenceRecord>& seqs,
    uint32_t seq_len,
    uint32_t& N_pad,
    uint32_t& D_pad)
{
    N_pad = align32(static_cast<uint32_t>(seqs.size()));
    D_pad = align32(seq_len * 4u);
    std::vector<float> S(static_cast<size_t>(N_pad) * D_pad, 0.0f);
    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto& b = seqs[i].bases;
        const size_t lim = std::min<size_t>(b.size(), seq_len);
        float* row = &S[i * D_pad];
        for (size_t p = 0; p < lim; ++p) {
            if (b[p] < 4) row[p * 4 + b[p]] = 1.0f;
        }
    }
    return S;
}

} // namespace abio
