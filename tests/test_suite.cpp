// ============================================================================
// tt-abiogenesis — Adversarial Fuzzing, Edge-Case & Biophysical Unit Test Suite
// Compiled with -fsanitize=address,undefined (ASan + UBSan) via `make test-asan`
// ============================================================================

#include "abio_types.hpp"
#include "abio_engines.hpp"
#include "seq_codec.hpp"
#include "tt_telemetry.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stack>
#include <string>
#include <vector>

using namespace abio;

namespace {

int g_passed = 0;
int g_failed = 0;

void expect(bool cond, const std::string& name) {
    if (cond) {
        g_passed++;
        std::cout << "  [PASS] " << name << "\n";
    } else {
        g_failed++;
        std::cerr << "  [FAIL] " << name << "\n";
    }
}

void verify_dot_bracket_valid(const SequenceRecord& seq, const FoldingResult& fr) {
    if (fr.dot_bracket.size() != seq.length()) {
        expect(false, "dot_bracket length matches sequence length (" + seq.id + ")");
        return;
    }
    std::stack<uint32_t> st;
    uint32_t pairs = 0;
    for (uint32_t i = 0; i < fr.dot_bracket.size(); ++i) {
        char c = fr.dot_bracket[i];
        if (c == '(') {
            st.push(i);
        } else if (c == ')') {
            if (st.empty()) {
                expect(false, "dot_bracket balanced stack underflow (" + seq.id + ")");
                return;
            }
            uint32_t open_i = st.top();
            st.pop();
            if (i - open_i <= MIN_HAIRPIN_LOOP) {
                expect(false, "hairpin steric loop constraint violated (" + seq.id + ")");
                return;
            }
            if (base_pair_affinity(seq.bases[open_i], seq.bases[i], seq.kind) <= 0.0f) {
                expect(false, "invalid non-complementary base pair in dot_bracket (" + seq.id + ")");
                return;
            }
            pairs++;
        } else if (c != '.') {
            expect(false, "illegal character in dot_bracket (" + seq.id + ")");
            return;
        }
    }
    if (!st.empty()) {
        expect(false, "dot_bracket unclosed '(' (" + seq.id + ")");
        return;
    }
    if (2 * pairs != fr.paired_bases) {
        expect(false, "paired_bases matches dot_bracket count (" + seq.id + ")");
        return;
    }
}

void test_fasta_adversarial_fuzz() {
    // 1. Malformed headers, CRLF, comments, empty records, IUPAC codes, binary bytes
    std::string nasty =
        "; legacy comment line\r\n"
        ">empty_rec\r\n"
        ">\r\n"
        "ACGTU\r\n"
        ">iupac_test degenerate bases\n"
        "RYSWKMBDHVN---...   \t\n"
        ">binary_garbage\n"
        "A\x01\x7f\x80\xff" "C\xfeG";
    nasty.push_back('\0'); // genuinely embedded NUL byte
    nasty += "U\n>dna_detect\nAAATTTGGGCCC\n";

    FastaParseStats st;
    auto recs = parse_fasta_string(nasty, PolymerKind::RNA, true, 12345, &st);
    expect(recs.size() == 4, "FASTA adversarial parse loads 4 non-empty records");
    expect(st.empty_records_skipped == 1, "FASTA adversarial skips 1 empty record");
    expect(st.ambiguous_bases_resolved == 11, "FASTA resolves all 11 IUPAC degenerate codes");
    expect(st.invalid_chars_skipped >= 4, "FASTA ignores non-IUPAC binary garbage");
    expect(recs[3].kind == PolymerKind::DNA, "FASTA auto-detects DNA when only T is present");

    // 2. Random binary fuzzing (500 mutated FASTA payloads) under ASan/UBSan
    Rng64 rng(0xDEADBEEF);
    bool no_invalid_bases = true;
    for (int iter = 0; iter < 500; ++iter) {
        uint32_t sz = rng.uniform_u32(400);
        std::string payload;
        payload.reserve(sz);
        for (uint32_t k = 0; k < sz; ++k) {
            uint32_t r = rng.uniform_u32(10);
            if (r == 0) payload.push_back('>');
            else if (r == 1) payload.push_back('\n');
            else if (r == 2) payload.push_back('\r');
            else payload.push_back(static_cast<char>(rng.uniform_u32(256)));
        }
        auto parsed = parse_fasta_string(payload, PolymerKind::RNA, true, iter);
        for (const auto& rec : parsed) {
            for (uint8_t b : rec.bases) {
                if (b >= 4) no_invalid_bases = false;
            }
        }
    }
    expect(no_invalid_bases, "FASTA 500-iteration binary fuzzer produces only valid {0..3} bases");
}

void test_folding_edge_cases_and_biophysics() {
    // Empty, 1-nt, 3-nt, 4-nt, homopolymer
    for (const char* cs : {"", "A", "ACG", "GCGC", "AAAAAAAAAA", "CCCCCCCCCCCC"}) {
        std::string s(cs);
        auto rec = make_sequence_from_str("edge_" + std::to_string(s.size()), s, PolymerKind::RNA);
        auto fr = fold_sequence_cpu(rec, TEMP_AMBIENT_K);
        verify_dot_bracket_valid(rec, fr);
        expect(fr.paired_bases == 0 && fr.mfe_kcal == 0.0, "No false pairs on edge/homopolymer len=" + std::to_string(s.size()));
    }

    // RNA allows G-U wobble pairing; DNA MUST reject G-T pairing! (No A/C so only G-U/G-T possible)
    auto rna_gu = make_sequence_from_str("rna_gu", "GGGGGGGGGGGGUUUUUUUUUUUU", PolymerKind::RNA);
    auto dna_gt = make_sequence_from_str("dna_gt", "GGGGGGGGGGGGTTTTTTTTTTTT", PolymerKind::DNA);
    auto fr_rna = fold_sequence_cpu(rna_gu, TEMP_AMBIENT_K);
    auto fr_dna = fold_sequence_cpu(dna_gt, TEMP_AMBIENT_K);
    verify_dot_bracket_valid(rna_gu, fr_rna);
    verify_dot_bracket_valid(dna_gt, fr_dna);
    expect(fr_rna.paired_bases > 0 && fr_dna.paired_bases == 0,
           "RNA supports G-U wobble pairs while DNA rejects G-T wobble pairs");

    // Adversarial temperatures: NaN, +Inf, -Inf, -100 K, 0 K, 1 K, 10000 K
    auto hp = make_sequence_from_str("hp_temp", "GGGGCCCCAAAAGGGGCCCC", PolymerKind::RNA);
    double bad_temps[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -50.0, 0.0, 1.0, 10000.0
    };
    bool all_finite = true;
    for (double T : bad_temps) {
        auto fr = fold_sequence_cpu(hp, T);
        verify_dot_bracket_valid(hp, fr);
        if (!std::isfinite(fr.mfe_kcal) || !std::isfinite(fr.boltzmann_partition_sum)) all_finite = false;
    }
    expect(all_finite, "BP-Fold finite & valid under adversarial temperatures (NaN/Inf/0K/-50K/10000K)");

    // Fuzz 100 random sequences of lengths 5..128 verifying strict dot-bracket validity
    auto fuzz_pool = generate_prebiotic_pool(100, 64, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, 999);
    for (const auto& rec : fuzz_pool) {
        auto fr = fold_sequence_cpu(rec, TEMP_AMBIENT_K);
        verify_dot_bracket_valid(rec, fr);
    }
    expect(true, "100 mixed prebiotic sequences satisfy strict dot-bracket & steric loop invariants");
}

void test_quasispecies_adversarial() {
    // Mixed-length cloud (adversarial self-Hamming check!)
    std::vector<SequenceRecord> mixed;
    mixed.push_back(make_sequence_from_str("m0", "GGGGCCCCAAAAGGGGCCCCUUUUAAAAGGGG"));
    mixed.push_back(make_sequence_from_str("m1", "GGGGCCCCAAAAGGGG")); // shorter!
    mixed.push_back(make_sequence_from_str("m2", "UUUUAAAACCCCGGGGUUUUAAAACCCCGGGGCCCC")); // longer!
    auto qs = run_quasispecies_sweep_cpu(mixed, 8.0, 30, {0.0, 0.05, 0.75, -0.5, 2.0, std::numeric_limits<double>::quiet_NaN()});
    bool ok = (qs.curve.size() == 6);
    for (const auto& pt : qs.curve) {
        if (!std::isfinite(pt.master_fraction) || !std::isfinite(pt.shannon_diversity)) ok = false;
        if (pt.master_fraction < -1e-6 || pt.master_fraction > 1.0001) ok = false;
    }
    expect(ok, "Eigen-QS handles mixed-length clouds and adversarial mu (NaN/-0.5/2.0)");

    // Single-genotype pool (N=1)
    std::vector<SequenceRecord> solo = {mixed[0]};
    auto qs1 = run_quasispecies_sweep_cpu(solo, 10.0, 10, {0.0, 0.1});
    expect(qs1.curve.size() == 2 && std::abs(qs1.curve[0].master_fraction - 1.0) < 1e-5,
           "Eigen-QS handles degenerate N=1 genotype pool");
}

void test_autocatalytic_adversarial() {
    // Tiny pools N=0, 1, 2, 5, 31, 33 + NaN density/dt
    for (uint32_t n : {0u, 1u, 2u, 5u, 31u, 33u}) {
        auto p = generate_prebiotic_pool(n, 32, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, 70 + n);
        auto r = run_autocatalytic_sim_cpu(p, std::numeric_limits<double>::quiet_NaN(), 20, -1.0f, 1986);
        expect(std::isfinite(r.final_total_biomass) && r.final_total_biomass >= 0.0,
               "Kauffman-RAF safe on N=" + std::to_string(n) + " with NaN density & negative dt");
    }

    // Exact Hordijk-Steel RAF verification on a hand-crafted 3-species autocatalytic cycle:
    // Food = {0, 1}; Reaction 0: 0 + 1 -> 2 catalyzed by 3; Reaction 1: 1 + 2 -> 3 catalyzed by 2
    std::vector<Reaction> rxns = {
        {0, 1, 2, {3}},
        {1, 2, 3, {2}},
        {0, 1, 4, {5}}, // uncatalyzed orphan (5 never produced) -> must be pruned!
    };
    uint32_t raf_sz = compute_maximal_raf_size(6, 2, rxns);
    expect(raf_sz == 2, "Hordijk-Steel exact maximal RAF finds 2-reaction cycle and prunes orphan");
}

void test_homology_and_wetdry_adversarial() {
    // Very short sequences (< k=4) -> zero-norm k-mer vectors must NOT produce NaN
    std::vector<SequenceRecord> tiny = {
        make_sequence_from_str("t0", ""),
        make_sequence_from_str("t1", "A"),
        make_sequence_from_str("t2", "AC"),
        make_sequence_from_str("t3", "ACG"),
        make_sequence_from_str("t4", "ACGUACGUACGU"),
        make_sequence_from_str("t5", "ACGUACGUACGU"),
    };
    auto hm3 = run_homology_search_cpu(tiny, 3, 0.5f, 5);
    auto hm4 = run_homology_search_cpu(tiny, 4, 0.5f, 5);
    expect(std::isfinite(hm3.mean_pairwise_similarity) && std::isfinite(hm4.mean_pairwise_similarity),
           "Kmer-Homology handles zero-norm short sequences without NaN (k=3 & k=4)");
    expect(!hm4.top_hits.empty() && hm4.top_hits[0].kmer_cosine > 0.999f,
           "Kmer-Homology identifies exact pair among short-sequence pool");

    // Invalid k throws cleanly
    bool threw = false;
    try { (void)run_homology_search_cpu(tiny, 5, 0.5f, 5); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "Kmer-Homology rejects unsupported k=5 with std::invalid_argument");

    // Wet-Dry zero cycles + adversarial NaN parameters
    auto wd_zero = run_wet_dry_evolution_cpu(tiny, 0, 0.1, 0.1, 0.01);
    expect(wd_zero.history.empty(), "WetDry-Sim handles cycles=0 cleanly");
    auto wd_nan = run_wet_dry_evolution_cpu(
        generate_prebiotic_pool(16, 24), 10,
        std::numeric_limits<double>::quiet_NaN(), 5.0, -0.5, -10.0, std::numeric_limits<double>::infinity());
    expect(wd_nan.history.size() == 10 && std::isfinite(wd_nan.best_mfe_kcal),
           "WetDry-Sim survives adversarial NaN/Inf/out-of-range rates and temperatures");
}

void test_kernel_reference_primitives() {
    std::vector<float> a = {0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<float> m = {0.0f, 1.0f, 1.0f, 1.0f};
    auto bp = cpu_ref_bp_boltzmann(a, m, 1.5f);
    expect(bp[0] == 0.0f && std::abs(bp[3] - std::exp(4.5f)) < 1e-4f, "Kernel #1 CPU ref bp_boltzmann exact");

    auto qs = cpu_ref_quasispecies_step({0.5f, 0.1f}, {0.2f, 0.8f}, 1.0f, 0.5f);
    expect(std::abs(qs[0] - 0.4f) < 1e-6f && qs[1] == 0.0f, "Kernel #2 CPU ref quasispecies_step ReLU clamp exact");

    auto ac = cpu_ref_autocat_step({1.0f, 0.01f}, {0.5f, 0.0f}, {0.1f, 0.0f}, 0.2f, 0.2f);
    expect(std::abs(ac[0] - (1.0f + 0.2f * (0.1f + 0.3f * 1.0f))) < 1e-5f, "Kernel #3 CPU ref autocat_rk_step exact");

    auto hm = cpu_ref_homology_filter({0.2f, 0.5f, 0.8f}, 0.5f);
    expect(hm[0] == 0.0f && hm[1] == 0.0f && std::abs(hm[2] - 0.09f) < 1e-6f, "Kernel #4 CPU ref homology_filter exact");
}

} // namespace

int main() {
    std::cout << "=== tt-abiogenesis Adversarial Fuzzing & ASan/UBSan Test Suite ===\n";
    test_fasta_adversarial_fuzz();
    test_folding_edge_cases_and_biophysics();
    test_quasispecies_adversarial();
    test_autocatalytic_adversarial();
    test_homology_and_wetdry_adversarial();
    test_kernel_reference_primitives();
    std::cout << "=== Summary: " << g_passed << " passed, " << g_failed << " failed ===\n";
    return (g_failed == 0) ? 0 : 1;
}
