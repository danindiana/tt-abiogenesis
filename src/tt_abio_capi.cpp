// ============================================================================
// tt-abiogenesis — C99 FFI Implementation (CPU & Dual-Grayskull Silicon)
// ============================================================================

#include "tt_abio_capi.h"
#include "abio_types.hpp"
#include "abio_engines.hpp"
#include "seq_codec.hpp"
#include "tt_telemetry.hpp"
#include "tt_abio_backend.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace abio;

struct AbioEngineHandle {
    TTAbioBackend backend;
    std::vector<SequenceRecord> fasta_seqs;
    std::string fasta_label;
    bool use_fasta = false;
};

namespace {

std::string jesc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

int32_t write_buf(const std::string& s, char* out, uint32_t cap) {
    if (!out || cap == 0) return -1;
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(s.size(), cap - 1));
    std::memcpy(out, s.data(), n);
    out[n] = '\0';
    return static_cast<int32_t>(n);
}

} // namespace

extern "C" {

AbioEngineHandle* abio_create(int32_t enable_tt, int32_t enable_dual, const char* kernel_dir) {
    try {
        auto* h = new AbioEngineHandle();
        if (enable_tt && TTAbioBackend::compiled_with_tt_metal()) {
            std::string kdir = (kernel_dir && kernel_dir[0]) ? kernel_dir : "kernels";
            try {
                h->backend.init(0, enable_dual != 0, kdir);
            } catch (...) {
                // Gracefully fall back to CPU if hardware is busy or absent
            }
        }
        return h;
    } catch (...) {
        return nullptr;
    }
}

void abio_destroy(AbioEngineHandle* h) {
    if (!h) return;
    try { h->backend.shutdown(); } catch (...) {}
    delete h;
}

int32_t abio_compiled_with_tt(void) {
    return TTAbioBackend::compiled_with_tt_metal() ? 1 : 0;
}

int32_t abio_is_silicon_ready(const AbioEngineHandle* h) {
    return (h && h->backend.is_ready()) ? 1 : 0;
}

int32_t abio_available_card_mask(const AbioEngineHandle* h) {
    return h ? h->backend.available_card_mask() : 0;
}

int32_t abio_get_active_mode(const AbioEngineHandle* h) {
    return h ? static_cast<int32_t>(h->backend.active_mode()) : 0;
}

int32_t abio_set_active_mode(AbioEngineHandle* h, int32_t mode) {
    if (!h) return 0;
    if (mode < 0 || mode > 3) return 0;
    return h->backend.set_active_mode(static_cast<CardSelectMode>(mode)) ? 1 : 0;
}

int32_t abio_describe_backend(const AbioEngineHandle* h, char* buf, uint32_t cap) {
    if (!h) return write_buf("uninitialized", buf, cap);
    return write_buf(h->backend.describe(), buf, cap);
}

int32_t abio_read_telemetry(int32_t dev_id, AbioCardTelemetryC* out) {
    if (!out) return 0;
    std::memset(out, 0, sizeof(*out));
    auto t = read_tt_card_telemetry(dev_id);
    out->dev_id    = t.dev_id;
    out->present   = t.present ? 1 : 0;
    std::strncpy(out->board_type, t.board_type.c_str(), sizeof(out->board_type) - 1);
    std::strncpy(out->pci_bdf,    t.pci_bdf.c_str(),    sizeof(out->pci_bdf) - 1);
    out->temp_c    = t.temp_c;
    out->power_w   = t.power_w;
    out->aiclk_mhz = t.aiclk_mhz;
    out->voltage_v = t.voltage_v;
    out->current_a = t.current_a;
    out->aer_total = t.aer_total;
    return t.present ? 1 : 0;
}

int32_t abio_run_fold_json(AbioEngineHandle* h, const char* seq_or_empty, uint32_t count,
                           uint32_t len, double temp_k, int32_t is_dna, uint64_t seed, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        PolymerKind kind = is_dna ? PolymerKind::DNA : PolymerKind::RNA;
        uint64_t eff_seed = resolve_seed(seed);
        std::vector<SequenceRecord> seqs;
        if (seq_or_empty && seq_or_empty[0]) {
            seqs.push_back(make_sequence_from_str("custom_seq", seq_or_empty, kind));
        } else if (h->use_fasta && !h->fasta_seqs.empty()) {
            size_t lim = std::min<size_t>(h->fasta_seqs.size(), std::clamp<uint32_t>(count, 1, 256));
            seqs.reserve(lim);
            for (size_t i = 0; i < lim; ++i) {
                auto rec = h->fasta_seqs[i];
                if (rec.bases.size() > 128) rec.bases.resize(128);
                seqs.push_back(std::move(rec));
            }
        } else {
            count = std::clamp<uint32_t>(count, 1, 256);
            len   = std::clamp<uint32_t>(len, 16, 128);
            seqs = generate_prebiotic_pool(count, len, PrebioticPoolType::MixedPrebioticSoup, kind, eff_seed);
        }
        DualRunTelemetry tel;
        auto folds = h->backend.fold_batch(seqs, temp_k, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(tel.mode_name) << "\",\"total_ms\":" << tel.total_ms
           << ",\"silicon_ms\":" << tel.silicon_ms << ",\"temp_k\":" << temp_k
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"results\":[";
        size_t show = std::min<size_t>(folds.size(), 24);
        for (size_t i = 0; i < show; ++i) {
            const auto& f = folds[i];
            if (i > 0) os << ",";
            os << "{\"id\":\"" << jesc(f.seq_id) << "\",\"seq\":\"" << jesc(seqs[i].to_string())
               << "\",\"db\":\"" << jesc(f.dot_bracket) << "\",\"gc\":" << seqs[i].gc_content()
               << ",\"mfe\":" << f.mfe_kcal << ",\"ens_fe\":" << f.ensemble_fe_kcal
               << ",\"mfe_prob\":" << f.mfe_probability << ",\"tm_c\":" << f.melting_temp_c
               << ",\"paired\":" << f.paired_fraction << ",\"loops\":" << f.stem_loop_count << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_quasispecies_json(AbioEngineHandle* h, uint32_t genotypes, uint32_t len,
                                   double sigma, uint32_t gens, uint64_t seed, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        genotypes = std::clamp<uint32_t>(genotypes, 16, 512);
        len       = std::clamp<uint32_t>(len, 16, 96);
        gens      = std::clamp<uint32_t>(gens, 10, 150);
        auto cloud = generate_quasispecies_cloud(genotypes, len, PolymerKind::RNA, resolve_seed(seed));
        std::vector<double> mus;
        double mu_max = std::min(0.28, std::max(0.10, 3.0 * std::log(std::max(sigma, 1.5)) / len));
        for (int i = 0; i <= 16; ++i) mus.push_back(mu_max * i / 16.0);

        DualRunTelemetry tel;
        auto r = h->backend.run_quasispecies_sweep(cloud, sigma, gens, mus, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(5);
        os << "{\"backend\":\"" << jesc(r.backend_name) << "\",\"compute_ms\":" << r.compute_ms
           << ",\"theo_mu\":" << r.theoretical_error_threshold
           << ",\"emp_mu\":" << r.empirical_error_threshold
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"curve\":[";
        for (size_t i = 0; i < r.curve.size(); ++i) {
            const auto& p = r.curve[i];
            if (i > 0) os << ",";
            os << "{\"mu\":" << p.mutation_rate << ",\"mf\":" << p.master_fraction
               << ",\"div\":" << p.shannon_diversity << ",\"hd\":" << p.mean_hamming_from_master << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_raf_sweep_json(AbioEngineHandle* h, uint32_t species, uint32_t len,
                                uint32_t steps, uint64_t seed, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        species = std::clamp<uint32_t>(species, 32, 256);
        len     = std::clamp<uint32_t>(len, 24, 96);
        steps   = std::clamp<uint32_t>(steps, 20, 150);
        uint64_t eff_seed = resolve_seed(seed);
        auto pool = generate_prebiotic_pool(species, len, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, eff_seed);
        std::vector<double> ps = {0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24};
        DualRunTelemetry tel;
        auto all = h->backend.run_autocatalytic_sweep(pool, ps, steps, 0.05f, eff_seed, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(tel.mode_name) << "\",\"total_ms\":" << tel.total_ms
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"points\":[";
        for (size_t i = 0; i < all.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"p\":" << ps[i] << ",\"raf\":" << all[i].max_raf_size
               << ",\"caf\":" << all[i].max_caf_size << ",\"irr\":" << all[i].irr_raf_size
               << ",\"biomass\":" << all[i].final_total_biomass << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_coop_race_json(AbioEngineHandle* h, uint32_t n_coop, uint32_t n_self,
                                uint32_t steps, uint64_t seed, double noise_sigma, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        n_coop = std::clamp<uint32_t>(n_coop, 4, 64);
        n_self = std::clamp<uint32_t>(n_self, 4, 64);
        steps  = std::clamp<uint32_t>(steps, 20, 200);
        DualRunTelemetry tel;
        auto r = h->backend.run_coop_vs_selfish(n_coop, n_self, steps, 0.08f, &tel, resolve_seed(seed), noise_sigma);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(r.backend_name) << "\",\"compute_ms\":" << r.compute_ms
           << ",\"final_coop\":" << r.final_coop_biomass << ",\"final_selfish\":" << r.final_selfish_biomass
           << ",\"ratio\":" << r.coop_advantage_ratio << ",\"coop\":[";
        for (size_t i = 0; i < r.coop_trajectory.size(); i += std::max<size_t>(1, r.coop_trajectory.size() / 40)) {
            if (i > 0) os << ",";
            os << r.coop_trajectory[i];
        }
        os << "],\"selfish\":[";
        for (size_t i = 0; i < r.selfish_trajectory.size(); i += std::max<size_t>(1, r.selfish_trajectory.size() / 40)) {
            if (i > 0) os << ",";
            os << r.selfish_trajectory[i];
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_homology_json(AbioEngineHandle* h, uint32_t count, uint32_t len,
                               uint32_t k, float tau, uint64_t seed, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        count = std::clamp<uint32_t>(count, 32, 2048);
        len   = std::clamp<uint32_t>(len, 24, 128);
        if (k != 3 && k != 4) k = 4;
        std::vector<SequenceRecord> seqs;
        if (h->use_fasta && h->fasta_seqs.size() >= 2) {
            size_t lim = std::min<size_t>(h->fasta_seqs.size(), 2048);
            seqs.assign(h->fasta_seqs.begin(), h->fasta_seqs.begin() + lim);
            count = static_cast<uint32_t>(seqs.size());
        } else {
            seqs = generate_prebiotic_pool(count, len, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, resolve_seed(seed));
        }
        DualRunTelemetry tel;
        auto r = h->backend.run_homology_search(seqs, k, tau, 10, &tel);
        double pairs_m = (static_cast<double>(count) * (count - 1) * 0.5) / 1e6;
        double comp_ms = (tel.compute_only_ms > 1e-6) ? tel.compute_only_ms : r.compute_ms;
        double comp_mpps = pairs_m / (comp_ms / 1000.0);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(r.backend_name) << "\",\"total_ms\":" << r.compute_ms
           << ",\"compute_ms\":" << comp_ms << ",\"mpairs_s\":" << comp_mpps
           << ",\"pairs_above_tau\":" << r.pairs_above_threshold
           << ",\"hh_motifs\":" << r.motif_hits_hammerhead
           << ",\"trna_motifs\":" << r.motif_hits_trna_tloop
           << ",\"purine_motifs\":" << r.motif_hits_polypurine
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"hits\":[";
        for (size_t i = 0; i < r.top_hits.size(); ++i) {
            const auto& x = r.top_hits[i];
            if (i > 0) os << ",";
            os << "{\"a\":\"" << jesc(x.id_a) << "\",\"b\":\"" << jesc(x.id_b)
               << "\",\"cos\":" << x.kmer_cosine << ",\"sw\":" << x.sw_score
               << ",\"id\":" << x.sw_identity << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_wetdry_json(AbioEngineHandle* h, uint32_t pop, uint32_t len, uint32_t cycles,
                             double hydrolysis, double ligation, double mutation, uint64_t seed,
                             char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        pop    = std::clamp<uint32_t>(pop, 16, 128);
        len    = std::clamp<uint32_t>(len, 20, 64);
        cycles = std::clamp<uint32_t>(cycles, 4, 60);
        uint64_t eff_seed = resolve_seed(seed);
        auto init = generate_prebiotic_pool(pop, len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, eff_seed);
        DualRunTelemetry tel;
        auto r = h->backend.run_wet_dry_evolution(init, cycles, hydrolysis, ligation, mutation, 308.15, 353.15, eff_seed, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(r.backend_name) << "\",\"compute_ms\":" << r.compute_ms
           << ",\"best_mfe\":" << r.best_mfe_kcal
           << ",\"best_seq\":\"" << jesc(r.best_sequence)
           << "\",\"best_db\":\"" << jesc(r.best_dot_bracket)
           << "\",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"history\":[";
        for (size_t i = 0; i < r.history.size(); ++i) {
            const auto& s = r.history[i];
            if (i > 0) os << ",";
            os << "{\"c\":" << s.cycle << ",\"len\":" << s.mean_length << ",\"gc\":" << s.mean_gc
               << ",\"mfe\":" << s.mean_mfe_kcal << ",\"tm\":" << s.mean_tm_c
               << ",\"rel\":" << s.strand_release_eff << ",\"proto\":" << s.active_protocells
               << ",\"ribo\":" << s.folded_ribozyme_candidates << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_neutral_net_json(AbioEngineHandle* h, const char* seq_or_empty, uint32_t len,
                                  uint32_t neighbors, double temp_k, uint64_t seed, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        neighbors = std::clamp<uint32_t>(neighbors, 16, 256);
        len       = std::clamp<uint32_t>(len, 16, 64);
        uint64_t eff_seed = resolve_seed(seed);
        SequenceRecord focal;
        if (seq_or_empty && seq_or_empty[0]) {
            focal = make_sequence_from_str("focal_custom", seq_or_empty, PolymerKind::RNA);
        } else if (h->use_fasta && !h->fasta_seqs.empty()) {
            focal = h->fasta_seqs[0];
            if (focal.bases.size() > 64) focal.bases.resize(64);
        } else {
            focal = (seed == 1994ULL)
                ? make_sequence_from_str("proto_ribo_hairpin", "GGCCGCGAUUGCGGCCAAAAGGCCGCGAUUGCGGCCAAAG", PolymerKind::RNA)
                : generate_prebiotic_pool(1, len, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, eff_seed)[0];
        }
        DualRunTelemetry tel;
        auto r = h->backend.run_neutral_network(focal, temp_k, neighbors, eff_seed, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(r.backend_name) << "\",\"compute_ms\":" << r.compute_ms
           << ",\"focal_seq\":\"" << jesc(r.focal_seq) << "\",\"focal_db\":\"" << jesc(r.focal_dot_bracket)
           << "\",\"mfe\":" << r.focal_mfe_kcal << ",\"mfe_prob\":" << r.focal_mfe_prob
           << ",\"neighbors\":" << r.neighbors_evaluated << ",\"strict\":" << r.strict_neutral_count
           << ",\"near\":" << r.near_neutral_count << ",\"rho\":" << r.mutational_robustness
           << ",\"unique\":" << r.unique_structures << ",\"eps\":" << r.structural_evolvability
           << ",\"mean_dbp\":" << r.mean_bp_distance << ",\"mean_dmfe\":" << r.mean_delta_mfe_kcal
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1 << "}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_evo_search_json(AbioEngineHandle* h, int32_t target, uint32_t gens,
                                 uint64_t seed, double temp_k, int32_t is_dna, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        ExperimentTarget tgt = static_cast<ExperimentTarget>(std::clamp(target, 0, 6));
        PolymerKind kind = is_dna ? PolymerKind::DNA : PolymerKind::RNA;
        gens = std::clamp<uint32_t>(gens, 4, 80);
        DualRunTelemetry tel;
        auto r = h->backend.run_evo_search(tgt, gens, seed, temp_k, kind, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"experiment\":\"" << jesc(r.experiment) << "\",\"backend\":\"" << jesc(r.backend_name)
           << "\",\"generations\":" << r.generations << ",\"seed_used\":" << r.seed_used
           << ",\"metric\":\"" << jesc(r.metric_label) << "\",\"init\":" << r.initial_score
           << ",\"best\":" << r.best_score << ",\"delta\":" << r.improvement_delta
           << ",\"summary\":\"" << jesc(r.best_summary) << "\",\"best_seq\":\"" << jesc(r.best_sequence)
           << "\",\"best_db\":\"" << jesc(r.best_dot_bracket) << "\",\"compute_ms\":" << r.compute_ms
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"traj\":[";
        for (size_t i = 0; i < r.score_trajectory.size(); ++i) {
            if (i > 0) os << ",";
            os << r.score_trajectory[i];
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_monte_carlo_json(AbioEngineHandle* h, int32_t target, uint32_t trials,
                                  uint64_t seed, double temp_k, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        ExperimentTarget tgt = static_cast<ExperimentTarget>(std::clamp(target, 0, 6));
        trials = std::clamp<uint32_t>(trials, 4, 128);
        DualRunTelemetry tel;
        auto r = h->backend.run_monte_carlo(tgt, trials, seed, temp_k, &tel);

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"experiment\":\"" << jesc(r.experiment) << "\",\"backend\":\"" << jesc(r.backend_name)
           << "\",\"metric\":\"" << jesc(r.metric_name) << "\",\"criterion\":\"" << jesc(r.phase_criterion)
           << "\",\"trials\":" << r.trials << ",\"base_seed\":" << r.base_seed
           << ",\"mean\":" << r.mean << ",\"std\":" << r.std_dev
           << ",\"ci_lo\":" << r.ci95_low << ",\"ci_hi\":" << r.ci95_high
           << ",\"min\":" << r.min_val << ",\"p05\":" << r.p05
           << ",\"median\":" << r.median << ",\"p95\":" << r.p95 << ",\"max\":" << r.max_val
           << ",\"phase_prob\":" << r.phase_transition_prob << ",\"compute_ms\":" << r.compute_ms
           << ",\"items_card0\":" << tel.items_card0 << ",\"items_card1\":" << tel.items_card1
           << ",\"hist\":[";
        for (size_t i = 0; i < r.hist_counts.size(); ++i) {
            if (i > 0) os << ",";
            os << r.hist_counts[i];
        }
        os << "],\"samples\":[";
        for (size_t i = 0; i < r.samples.size(); ++i) {
            if (i > 0) os << ",";
            os << r.samples[i];
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_dna_saturation_json(AbioEngineHandle* h, uint32_t dna_length, uint32_t burst_iters,
                                     int32_t quick, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        const std::vector<SequenceRecord>* custom = (h->use_fasta && !h->fasta_seqs.empty()) ? &h->fasta_seqs : nullptr;
        std::string src = custom ? ("fasta:" + h->fasta_label) : "synthetic";
        auto r = h->backend.run_dna_saturation(dna_length, burst_iters, quick != 0, custom, src);
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(r.backend_name)
           << "\",\"source\":\"" << jesc(r.source_label)
           << "\",\"dna_len\":" << r.dna_length << ",\"iters\":" << r.burst_iters
           << ",\"total_ms\":" << r.total_ms << ",\"peak_mpairs\":" << r.peak_mpairs_per_sec
           << ",\"peak_gbp\":" << r.peak_gbp_pairs_per_sec << ",\"peak_tflops\":" << r.peak_tflops
           << ",\"fold_kseq\":" << r.peak_dna_fold_kseq_s
           << ",\"dual_eff\":" << r.dual_scaling_efficiency
           << ",\"sat_ratio\":" << r.saturation_ratio
           << ",\"power_w\":" << r.combined_power_w << ",\"mpairs_w\":" << r.mpairs_per_watt
           << ",\"c0_temp\":" << r.card0_load_temp_c << ",\"c0_power\":" << r.card0_load_power_w
           << ",\"c0_clk\":" << r.card0_load_aiclk_mhz
           << ",\"c1_temp\":" << r.card1_load_temp_c << ",\"c1_power\":" << r.card1_load_power_w
           << ",\"c1_clk\":" << r.card1_load_aiclk_mhz << ",\"aer\":" << r.aer_errors
           << ",\"ramp\":[";
        for (size_t i = 0; i < r.ramp.size(); ++i) {
            const auto& p = r.ramp[i];
            if (i > 0) os << ",";
            os << "{\"n\":" << p.batch_n << ",\"pairs\":" << p.dna_pairs
               << ",\"ms\":" << p.compute_ms << ",\"mpairs\":" << p.mpairs_per_sec
               << ",\"gbp\":" << p.gbp_pairs_per_sec << ",\"gflops\":" << p.gflops << "}";
        }
        os << "],\"workloads\":[";
        for (size_t i = 0; i < r.workloads.size(); ++i) {
            const auto& w = r.workloads[i];
            if (i > 0) os << ",";
            os << "{\"name\":\"" << jesc(w.workload) << "\",\"unit\":\"" << jesc(w.unit_label)
               << "\",\"n\":" << w.batch_n << ",\"rate\":" << w.primary_rate
               << ",\"gbp\":" << w.gbp_per_sec << ",\"gflops\":" << w.gflops
               << ",\"ms\":" << w.latency_ms << ",\"per_w\":" << w.rate_per_watt << "}";
        }
        os << "],\"devices\":[";
        for (size_t i = 0; i < r.devices.size(); ++i) {
            const auto& d = r.devices[i];
            if (i > 0) os << ",";
            os << "{\"dev\":\"" << jesc(d.device_label) << "\",\"cores\":" << d.cores
               << ",\"mpairs\":" << d.peak_mpairs_s << ",\"gbp\":" << d.peak_gbp_s
               << ",\"gflops\":" << d.peak_gflops << ",\"power\":" << d.power_w
               << ",\"temp\":" << d.temp_c << ",\"clk\":" << d.aiclk_mhz
               << ",\"speedup\":" << d.speedup_vs_cpu << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_run_dna_burnin_tick_json(AbioEngineHandle* h, uint32_t dna_length, uint32_t batch_n,
                                      uint32_t burst_iters, char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        const std::vector<SequenceRecord>* custom = (h->use_fasta && !h->fasta_seqs.empty()) ? &h->fasta_seqs : nullptr;
        std::string src = custom ? ("fasta:" + h->fasta_label) : "synthetic";
        auto t = h->backend.run_dna_burnin_tick(dna_length, batch_n, burst_iters, custom, src);
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"backend\":\"" << jesc(t.backend_name) << "\",\"source\":\"" << jesc(t.source_label)
           << "\",\"n\":" << t.batch_n << ",\"dna_len\":" << t.dna_length << ",\"iters\":" << t.burst_iters
           << ",\"pairs\":" << t.pairs_processed << ",\"ms\":" << t.elapsed_ms
           << ",\"mpairs_4mer\":" << t.mpairs_4mer_s << ",\"mpairs_ham\":" << t.mpairs_hamming_s
           << ",\"gbp\":" << t.gbp_pairs_s << ",\"tflops\":" << t.tflops
           << ",\"c0_temp\":" << t.card0_temp_c << ",\"c0_power\":" << t.card0_power_w << ",\"c0_clk\":" << t.card0_aiclk_mhz
           << ",\"c1_temp\":" << t.card1_temp_c << ",\"c1_power\":" << t.card1_power_w << ",\"c1_clk\":" << t.card1_aiclk_mhz
           << ",\"power_w\":" << t.total_power_w << ",\"mpairs_w\":" << t.mpairs_per_watt
           << ",\"aer\":" << t.aer_errors << "}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_load_fasta_file(AbioEngineHandle* h, const char* fasta_path, char* out, uint32_t cap) {
    if (!h || !fasta_path || !fasta_path[0]) return -1;
    try {
        std::string path(fasta_path);
        auto seqs = load_fasta_file(path);
        if (seqs.empty()) {
            return write_buf("{\"loaded\":false,\"error\":\"No valid DNA/RNA sequences found in FASTA\"}", out, cap);
        }
        size_t pos = path.find_last_of("/\\");
        std::string base = (pos == std::string::npos) ? path : path.substr(pos + 1);
        uint32_t min_l = UINT32_MAX, max_l = 0;
        double sum_l = 0.0, sum_gc = 0.0;
        uint32_t dna_cnt = 0;
        for (const auto& s : seqs) {
            uint32_t l = static_cast<uint32_t>(s.bases.size());
            min_l = std::min(min_l, l);
            max_l = std::max(max_l, l);
            sum_l += l;
            sum_gc += s.gc_content();
            if (s.kind == PolymerKind::DNA) dna_cnt++;
        }
        h->fasta_seqs = std::move(seqs);
        h->fasta_label = base;
        h->use_fasta = true;

        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"loaded\":true,\"path\":\"" << jesc(path) << "\",\"label\":\"" << jesc(base)
           << "\",\"count\":" << h->fasta_seqs.size()
           << ",\"min_len\":" << min_l << ",\"max_len\":" << max_l
           << ",\"mean_len\":" << (sum_l / h->fasta_seqs.size())
           << ",\"mean_gc\":" << (sum_gc / h->fasta_seqs.size())
           << ",\"is_dna\":" << (dna_cnt * 2 >= h->fasta_seqs.size() ? "true" : "false") << "}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"loaded\":false,\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

int32_t abio_set_use_fasta(AbioEngineHandle* h, int32_t enable) {
    if (!h) return 0;
    h->use_fasta = (enable != 0) && !h->fasta_seqs.empty();
    return h->use_fasta ? 1 : 0;
}

int32_t abio_bench_kernels_json(AbioEngineHandle* h, uint32_t rows, uint32_t cols,
                                char* out, uint32_t cap) {
    if (!h) return -1;
    try {
        auto kb = h->backend.benchmark_custom_kernels(rows, cols);
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{\"kernels\":[";
        for (size_t i = 0; i < kb.size(); ++i) {
            const auto& r = kb[i];
            if (i > 0) os << ",";
            os << "{\"name\":\"" << jesc(r.kernel_name) << "\",\"card\":\"" << jesc(r.card_name)
               << "\",\"unfused_us\":" << r.unfused_us << ",\"fused_us\":" << r.fused_us
               << ",\"speedup\":" << r.speedup << ",\"pcc\":" << r.pcc << "}";
        }
        os << "]}";
        return write_buf(os.str(), out, cap);
    } catch (const std::exception& e) {
        return write_buf(std::string("{\"error\":\"") + jesc(e.what()) + "\"}", out, cap);
    }
}

} // extern "C"
