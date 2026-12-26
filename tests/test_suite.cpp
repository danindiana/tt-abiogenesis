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

    // Kernel #5 (wetdry_fitness): midpoint Tm==T_dry -> rel=0.5, low stab clamped to 0.05, NaN-safe
    auto [w_rel, w_fit] = cpu_ref_wetdry_fitness(
        {0.5f, -5.0f, std::numeric_limits<float>::quiet_NaN()},
        {0.4f,  0.0f, 0.2f},
        {80.0f, 62.0f, 92.0f},
        {0.5f,  0.0f, 0.5f},
        80.0f, 1.0f / 6.0f);
    float exp_fit0 = (0.35f + 0.65f * 0.5f) * (0.80f + 0.40f * 0.5f) * (0.30f + 1.65f * 0.5f + 0.55f * 0.4f);
    expect(std::abs(w_rel[0] - 0.5f) < 1e-6f && std::abs(w_fit[0] - exp_fit0) < 1e-5f,
           "Kernel #5 CPU ref wetdry_fitness exact at Tm==T_dry midpoint");
    expect(w_rel[1] > 0.95f && std::abs(w_fit[1] - 0.05f) < 1e-6f,
           "Kernel #5 CPU ref wetdry_fitness enforces 0.05 floor clamp & high-T release");
    expect(std::isfinite(w_rel[2]) && std::isfinite(w_fit[2]) && w_fit[2] >= 0.05f,
           "Kernel #5 CPU ref wetdry_fitness survives adversarial NaN inputs");

    // Kernel #6 (gray_scott_rd): steady-state equilibrium, periodic corner wraparound, [0,1] clamp & NaN safety
    {
        // Uniform (U=1, V=0) is exact fixed point of Gray-Scott (lap=0, U*V^2=0, F*(1-U)=0)
        std::vector<float> U_eq(16, 1.0f), V_eq(16, 0.0f);
        auto [u1, v1] = cpu_ref_gray_scott_rd(U_eq, V_eq, 4, 4, 0.16f, 0.08f, 0.035f, 0.065f, 1.0f);
        bool eq_ok = true;
        for (size_t i = 0; i < 16; ++i)
            if (std::abs(u1[i] - 1.0f) > 1e-6f || std::abs(v1[i]) > 1e-6f) eq_ok = false;
        expect(eq_ok, "Kernel #6 CPU ref gray_scott_rd preserves (U=1, V=0) steady state");

        // Single delta pulse at corner (0,0) must diffuse periodically to (3,0), (1,0), (0,3), (0,1)!
        std::vector<float> U_p(16, 0.5f), V_p(16, 0.0f);
        V_p[0] = 0.5f;
        auto [up, vp] = cpu_ref_gray_scott_rd(U_p, V_p, 4, 4, 0.16f, 0.08f, 0.0f, 0.0f, 1.0f);
        const float exp_nbr = 0.08f * 0.5f; // Dv * V[0,0] = 0.04
        expect(std::abs(vp[3 * 4 + 0] - exp_nbr) < 1e-6f &&
               std::abs(vp[0 * 4 + 3] - exp_nbr) < 1e-6f &&
               std::abs(vp[1 * 4 + 0] - exp_nbr) < 1e-6f &&
               std::abs(vp[0 * 4 + 1] - exp_nbr) < 1e-6f,
               "Kernel #6 CPU ref gray_scott_rd enforces exact toroidal 2D 5-point wraparound");

        // Adversarial NaN & extreme out-of-range inputs stay finite & clamped in [0, 1]
        std::vector<float> U_adv = {std::numeric_limits<float>::quiet_NaN(), 5.0f, -3.0f, 0.5f};
        std::vector<float> V_adv = {0.2f, std::numeric_limits<float>::infinity(), 2.0f, -1.0f};
        auto [ua, va] = cpu_ref_gray_scott_rd(U_adv, V_adv, 2, 2);
        bool adv_ok = true;
        for (size_t i = 0; i < 4; ++i)
            if (!std::isfinite(ua[i]) || !std::isfinite(va[i]) ||
                ua[i] < 0.0f || ua[i] > 1.0f || va[i] < 0.0f || va[i] > 1.0f) adv_ok = false;
        expect(adv_ok, "Kernel #6 CPU ref gray_scott_rd guards NaN/Inf and clamps outputs to [0,1]");
    }

    // Kernel #7 (abio_rk4_replicator): exact logistic solution accuracy (O(dt^4)), equilibrium & NaN safety
    {
        // Exact logistic ODE dx/dt = x*(1 - x) from x0 = 0.2 over dt = 0.25:
        //   x_exact(t) = 1 / (1 + ((1 - x0)/x0) * exp(-t)) = 1 / (1 + 4 * exp(-0.25))
        auto y_rk4 = cpu_ref_rk4_replicator({0.2f, 1.0f, std::numeric_limits<float>::quiet_NaN()},
                                            {1.0f, 1.0f, 0.8f},
                                            {0.0f, 0.0f, 0.2f},
                                            {0.0f, 0.0f, 0.05f}, 0.25f);
        double x_exact = 1.0 / (1.0 + 4.0 * std::exp(-0.25));
        expect(std::abs(y_rk4[0] - x_exact) < 1e-6,
               "Kernel #7 CPU ref abio_rk4_replicator matches exact logistic ODE to <1e-6 (O(dt^4))");
        expect(std::abs(y_rk4[1] - 1.0f) < 1e-6f && std::isfinite(y_rk4[2]) &&
               y_rk4[2] >= 0.0f && y_rk4[2] <= 1.0f,
               "Kernel #7 CPU ref abio_rk4_replicator preserves x=1 fixed point & guards NaN");
    }
}

void test_ten_paper_algorithms_adversarial() {
    // 1. Turner 2004 nearest-neighbor stacking & thermal monotonicity
    float gc_cg_298 = turner_stack_dg_kcal(2, 1, 298.15); // GC over CG
    float gc_cg_353 = turner_stack_dg_kcal(2, 1, 353.15);
    float au_ua_298 = turner_stack_dg_kcal(0, 3, 298.15); // AU over UA
    float nan_stack = turner_stack_dg_kcal(2, 1, std::numeric_limits<double>::quiet_NaN());
    expect(gc_cg_298 < au_ua_298 && gc_cg_298 < gc_cg_353 && std::isfinite(nan_stack),
           "Turner 2004 stacking: GC/CG stabler than AU/UA, destabilizes with T, NaN-safe");

    // 2. GNRA tetraloop bonus + McCaskill (1990) exact second-law bound (G_ens <= G_MFE)
    auto gnra_seq = make_sequence_from_str("gnra_hp", "GGGGCCCGAAAGGGCCCC", PolymerKind::RNA);
    auto fr_gnra = fold_sequence_cpu(gnra_seq, TEMP_AMBIENT_K);
    verify_dot_bracket_valid(gnra_seq, fr_gnra);
    expect(fr_gnra.ensemble_fe_kcal <= fr_gnra.mfe_kcal + 1e-6 &&
           fr_gnra.mfe_probability > 0.0 && fr_gnra.mfe_probability <= 1.0 &&
           std::isfinite(fr_gnra.ensemble_defect_kcal),
           "McCaskill (1990) PF satisfies G_ens <= MFE and p_MFE in (0,1]");

    // 3. Hordijk & Steel (2004) CAF vs RAF bootstrap gap + irrRAF minimal core
    // Bootstrap cycle: 0+1->2 (cat 3), 1+2->3 (cat 2) => RAF=2, CAF=0 (no food catalyst!), irrRAF=2
    std::vector<Reaction> boot = {
        {0, 1, 2, {3}},
        {1, 2, 3, {2}},
        {0, 1, 4, {2}}, // redundant leaf reaction -> pruned in irrRAF!
    };
    uint32_t raf_b = compute_maximal_raf_size(6, 2, boot);
    uint32_t caf_b = compute_maximal_caf_size(6, 2, boot);
    uint32_t irr_b = compute_irreducible_raf_size(6, 2, boot);
    expect(raf_b == 3 && caf_b == 0 && irr_b == 2,
           "Hordijk-Steel (2004): bootstrap cycle gives maxRAF=3, maxCAF=0, irrRAF=2");

    // 4. Vaidya et al. (2012) Cooperative vs Selfish race + degenerate zero-species guard
    auto cr = run_coop_vs_selfish_cpu(16, 16, 120, 0.08f);
    expect(cr.coop_advantage_ratio > 1.25 && std::isfinite(cr.final_coop_biomass),
           "Vaidya (2012) cooperative network outcompetes selfish loops");
    auto cr_deg = run_coop_vs_selfish_cpu(0, 0, 10, -5.0f);
    expect(cr_deg.coop_trajectory.empty(), "Vaidya Coop-Race safe on degenerate N=0 and negative dt");

    // 5. Schuster et al. (1994) base-pair distance & Neutral-Network invariants
    expect(base_pair_distance("(((...)))", "(((...)))") == 0, "base_pair_distance identical == 0");
    expect(base_pair_distance("(((...)))", "((.....))") == 1, "base_pair_distance 1-pair diff == 1");
    auto nn = run_neutral_network_cpu(gnra_seq, TEMP_AMBIENT_K, 54, 1994);
    expect(nn.neighbors_evaluated == 54 && nn.mutational_robustness >= 0.0 && nn.mutational_robustness <= 1.0 &&
           nn.structural_evolvability > 0.0 && nn.structural_evolvability <= 1.0,
           "Schuster (1994) Neutral-Net produces valid rho & eps in [0,1]");
    auto nn_empty = run_neutral_network_cpu(make_sequence_from_str("e", ""), TEMP_AMBIENT_K, 10);
    expect(nn_empty.neighbors_evaluated == 0, "Schuster Neutral-Net safe on empty sequence");

    // 6. Damer & Deamer (2020) duplex T_m & protocell Wet-Dry metrics
    expect(estimate_duplex_tm_c(0.80, 40) > estimate_duplex_tm_c(0.20, 40),
           "Duplex melting T_m increases monotonically with GC content");
    auto wd = run_wet_dry_evolution_cpu(generate_prebiotic_pool(24, 32), 8, 0.14, 0.16, 0.015);
    bool wd_ok = (wd.history.size() == 8);
    for (const auto& h : wd.history) {
        if (h.strand_release_eff < 0.0 || h.strand_release_eff > 1.0 ||
            h.length_std_dev < 0.0 || h.symmetry_breaking_idx < 0.0 || h.symmetry_breaking_idx > 1.0001) {
            wd_ok = false;
        }
    }
    expect(wd_ok, "Damer-Deamer (2020) WetDry protocell & Tm strand-release metrics valid");
}

void test_evo_search_randomization_and_monte_carlo() {
    // 1. Seed resolution: fixed is deterministic, 0 draws entropy
    expect(resolve_seed(42) == 42, "resolve_seed preserves explicit non-zero seed");
    uint64_t r1 = resolve_seed(0), r2 = resolve_seed(0);
    expect(r1 != 0 && r2 != 0 && r1 != r2, "resolve_seed(0) draws distinct non-zero random seeds");

    // 2. All 6 evolutionary search processes produce valid non-regressing best scores
    auto ef = run_evo_search_fold_cpu(36, TEMP_AMBIENT_K, PolymerKind::RNA, 20, 101);
    expect(ef.best_score >= ef.initial_score && !ef.best_sequence.empty() && ef.best_dot_bracket.size() == 36,
           "EvoSearch(BP-Fold) improves/preserves stability with valid dot-bracket");

    auto eq = run_evo_search_quasispecies_cpu(32, 32, 4, 102);
    expect(eq.score_trajectory.size() == 5 && std::isfinite(eq.best_score),
           "EvoSearch(Eigen-QS) produces finite resilience trajectory");

    auto er = run_evo_search_raf_cpu(32, 32, 0.08, 6, 103);
    expect(er.best_score >= er.initial_score && std::isfinite(er.best_score),
           "EvoSearch(Kauffman-RAF) evolves non-decreasing RAF size");

    auto eh = run_evo_search_homology_cpu(48, 36, 5, 104);
    expect(eh.best_score >= eh.initial_score && eh.score_trajectory.size() == 6,
           "EvoSearch(Homology) converges homologous pairs cleanly");

    auto ew = run_evo_search_wetdry_cpu(16, 24, 6, 4, 105);
    expect(ew.best_score >= ew.initial_score && !ew.best_sequence.empty(),
           "EvoSearch(WetDry) optimizes geochemical parameters cleanly");

    auto en = run_evo_search_neutral_walk_cpu(32, TEMP_AMBIENT_K, 4, 106);
    expect(en.best_score >= en.initial_score && en.best_score <= 1.0,
           "EvoSearch(Neutral-Net) adaptive walk produces valid robustness in [0,1]");

    // 3. Monte-Carlo statistical invariants across all 7 experiment targets
    ExperimentTarget all_targets[] = {
        ExperimentTarget::Fold, ExperimentTarget::Quasispecies, ExperimentTarget::Raf,
        ExperimentTarget::CoopRace, ExperimentTarget::Homology, ExperimentTarget::WetDry,
        ExperimentTarget::NeutralNet
    };
    bool mc_all_ok = true;
    for (auto tgt : all_targets) {
        auto mc = run_monte_carlo_cpu(tgt, 6, 555, TEMP_AMBIENT_K);
        uint32_t hsum = 0;
        for (uint32_t c : mc.hist_counts) hsum += c;
        bool ok = (mc.trials == 6) && (hsum == 6) &&
                  std::isfinite(mc.mean) && std::isfinite(mc.std_dev) &&
                  (mc.min_val <= mc.p05 + 1e-9) && (mc.p05 <= mc.median + 1e-9) &&
                  (mc.median <= mc.p95 + 1e-9) && (mc.p95 <= mc.max_val + 1e-9) &&
                  (mc.ci95_low <= mc.mean + 1e-9) && (mc.mean <= mc.ci95_high + 1e-9) &&
                  (mc.phase_transition_prob >= 0.0 && mc.phase_transition_prob <= 1.0);
        if (!ok) mc_all_ok = false;
    }
    expect(mc_all_ok, "Monte-Carlo statistical invariants hold across all 7 experiment targets");

    // 4. Adversarial Monte-Carlo: trials=1 clamp & CoopRace NaN noise guard
    auto mc_clamp = run_monte_carlo_cpu(ExperimentTarget::CoopRace, 1, 0, std::numeric_limits<double>::quiet_NaN());
    expect(mc_clamp.trials == 2 && std::isfinite(mc_clamp.mean),
           "Monte-Carlo clamps degenerate trials=1 and guards NaN temperature");
    auto cr_nan = run_coop_vs_selfish_cpu(8, 8, 20, 0.08f, 0, std::numeric_limits<double>::quiet_NaN());
    expect(std::isfinite(cr_nan.coop_advantage_ratio), "CoopRace randomized noise guards NaN sigma");

    // 5. DNA Saturation Throughput benchmark invariants & adversarial clamping
    auto sat = run_dna_saturation_cpu(64, 1, true);
    expect(sat.ramp.size() == 3 && sat.workloads.size() == 3 && !sat.devices.empty(),
           "DNA Saturation reports 3 ramp points, 3 DNA workloads & device bars");
    expect(sat.peak_mpairs_per_sec > 0.0 && sat.peak_gbp_pairs_per_sec > 0.0 &&
           sat.peak_tflops > 0.0 && sat.peak_dna_fold_kseq_s > 0.0 &&
           sat.saturation_ratio > 0.0 && sat.saturation_ratio <= 1.0 + 1e-9,
           "DNA Saturation metrics (Mpairs/s, Gbp/s, TFLOPS, kSeq/s, ratio) are positive & finite");
    auto sat_clamp = run_dna_saturation_cpu(0, 0, true);
    expect(sat_clamp.dna_length == 32 && sat_clamp.burst_iters == 1 && sat_clamp.peak_mpairs_per_sec > 0.0,
           "DNA Saturation clamps degenerate dna_length=0 and burst_iters=0 safely");

    // 6. Streaming Burn-In tick & custom FASTA pool tiling invariants
    std::vector<SequenceRecord> custom_fa = {
        make_sequence_from_str("fa1", "GCGCGCAAAAGCGCGCGCTAGCTAGCTAGC", PolymerKind::DNA),
        make_sequence_from_str("fa2", "ATGCGATCGTAGCTAGCTAGCGCTAGCTAG", PolymerKind::DNA),
    };
    auto tick = run_dna_burnin_tick_cpu(64, 128, 2, &custom_fa, "fasta:test.fa");
    expect(tick.source_label == "fasta:test.fa" && tick.pairs_processed > 0 &&
           tick.mpairs_4mer_s > 0.0 && tick.tflops > 0.0 && std::isfinite(tick.gbp_pairs_s),
           "DNA Burn-In tick processes custom FASTA pool with valid throughput metrics");
    auto sat_fa = run_dna_saturation_cpu(64, 1, true, &custom_fa, "fasta:test.fa");
    expect(sat_fa.source_label == "fasta:test.fa" && sat_fa.peak_mpairs_per_sec > 0.0,
           "DNA Saturation accepts custom FASTA pool & preserves source label");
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
    test_ten_paper_algorithms_adversarial();
    test_evo_search_randomization_and_monte_carlo();
    std::cout << "=== Summary: " << g_passed << " passed, " << g_failed << " failed ===\n";
    return (g_failed == 0) ? 0 : 1;
}
