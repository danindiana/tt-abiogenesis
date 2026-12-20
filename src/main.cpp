// ============================================================================
// tt-abiogenesis — CLI & Research Experiment Runner
// Computational Origin-of-Life (Abiogenesis) Research Engine on Dual
// Tenstorrent Grayskull ASICs (e150 108c + e75 88c = 196 RISC-V Tensix Cores)
// ============================================================================

#include "abio_types.hpp"
#include "abio_engines.hpp"
#include "seq_codec.hpp"
#include "tt_telemetry.hpp"
#include "tt_abio_backend.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace abio;

namespace {

void print_usage() {
    std::cout <<
        "tt-abiogenesis — Dual Tenstorrent Grayskull Abiogenesis DNA/RNA Research Engine\n"
        "Usage: tt-abiogenesis[-tt] <command> [options]\n\n"
        "Commands:\n"
        "  hw-info                                   Inspect Tenstorrent ASIC sysfs telemetry\n"
        "  gen-fasta     [--out F] [--count N] [--len L] [--pool mixed|random|vent|ribozyme|autocat] [--kind rna|dna]\n"
        "  fold          [--fasta F | --count N --len L] [--temp K] [--mode dual|card0|card1|cpu]\n"
        "  quasispecies  [--genotypes N] [--len L] [--sigma S] [--gens G] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  autocat       [--species N] [--len L] [--density P] [--steps S] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  homology      [--fasta F | --count N --len L] [--k 3|4] [--tau T] [--top K] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  wetdry        [--pop N] [--len L] [--cycles C] [--hydrolysis H] [--ligation L] [--mutation M] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  neutral-net   [--seq S | --len L] [--neighbors N] [--temp K] [--seed S] [--evolve-search] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  coop-race     [--coop N] [--selfish M] [--steps S] [--seed S] [--noise R] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  evo-search    [--target fold|quasispecies|raf|homology|wetdry|neutral-net] [--gens G] [--seed S] [--temp K] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  monte-carlo   [--target fold|quasispecies|raf|coop|homology|wetdry|neutral-net] [--trials M] [--seed S] [--temp K] [--mode dual|card0|card1|cpu] [--json F]\n"
        "  bench-kernels [--rows R] [--cols C] [--json F]\n"
        "  bench-suite   [--out-dir data]            Run full Dual-Grayskull research & scaling suite\n"
        "  audit         [--mode dual|card0|cpu]     Verify CPU-vs-Silicon parity & biophysical invariants\n";
}

std::string get_arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == key) return std::string(argv[i + 1]);
    }
    return def;
}

uint32_t get_u32(int argc, char** argv, const std::string& key, uint32_t def) {
    auto s = get_arg(argc, argv, key, "");
    if (s.empty()) return def;
    long long v = std::stoll(s);
    if (v < 0 || v > static_cast<long long>(UINT32_MAX)) {
        throw std::invalid_argument("Option " + key + " must be a non-negative 32-bit integer (got: " + s + ")");
    }
    return static_cast<uint32_t>(v);
}

double get_f64(int argc, char** argv, const std::string& key, double def) {
    auto s = get_arg(argc, argv, key, "");
    if (s.empty()) return def;
    double v = std::stod(s);
    if (!std::isfinite(v)) {
        throw std::invalid_argument("Option " + key + " must be a finite number (got: " + s + ")");
    }
    return v;
}

bool has_flag(int argc, char** argv, const std::string& key) {
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == key) return true;
    }
    return false;
}

uint64_t get_u64(int argc, char** argv, const std::string& key, uint64_t def) {
    auto s = get_arg(argc, argv, key, "");
    if (s.empty()) return def;
    long long v = std::stoll(s);
    if (v < 0) throw std::invalid_argument("Option " + key + " must be non-negative (got: " + s + ")");
    return static_cast<uint64_t>(v);
}

ExperimentTarget parse_target(const std::string& t) {
    if (t == "quasispecies" || t == "qs") return ExperimentTarget::Quasispecies;
    if (t == "raf" || t == "autocat")     return ExperimentTarget::Raf;
    if (t == "coop" || t == "coop-race")  return ExperimentTarget::CoopRace;
    if (t == "homology" || t == "hom")    return ExperimentTarget::Homology;
    if (t == "wetdry" || t == "wd")       return ExperimentTarget::WetDry;
    if (t == "neutral-net" || t == "nn")  return ExperimentTarget::NeutralNet;
    return ExperimentTarget::Fold;
}

CardSelectMode parse_mode(const std::string& m) {
    if (m == "cpu")   return CardSelectMode::CpuOnly;
    if (m == "card0") return CardSelectMode::Card0Only;
    if (m == "card1") return CardSelectMode::Card1Only;
    return CardSelectMode::DualBoth;
}

PrebioticPoolType parse_pool(const std::string& p) {
    if (p == "random")   return PrebioticPoolType::RandomUniform;
    if (p == "vent")     return PrebioticPoolType::HydrothermalGCRich;
    if (p == "ribozyme") return PrebioticPoolType::ProtoRibozymePool;
    if (p == "autocat")  return PrebioticPoolType::AutocatalyticPairs;
    return PrebioticPoolType::MixedPrebioticSoup;
}

PolymerKind parse_kind(const std::string& k) {
    return (k == "dna" || k == "DNA") ? PolymerKind::DNA : PolymerKind::RNA;
}

void init_backend_for_mode(TTAbioBackend& be, CardSelectMode req_mode, const std::string& kdir = "kernels") {
    if (req_mode == CardSelectMode::CpuOnly || !TTAbioBackend::compiled_with_tt_metal()) {
        return;
    }
    bool want_dual = (req_mode == CardSelectMode::DualBoth);
    int primary = (req_mode == CardSelectMode::Card1Only) ? 1 : 0;
    if (be.init(primary, want_dual, kdir)) {
        be.set_active_mode(req_mode);
    }
}

void print_hw_info() {
    auto cards = discover_tt_cards();
    std::cout << "=== Tenstorrent Hardware Telemetry ===\n";
    std::cout << "TT-Metal Compiled: " << (TTAbioBackend::compiled_with_tt_metal() ? "YES (Dual Grayskull RISC-V Tensix)" : "NO (Portable CPU Build)") << "\n";
    if (cards.empty()) {
        std::cout << "No /sys/class/tenstorrent devices detected.\n";
        return;
    }
    for (const auto& c : cards) {
        std::cout << "  dev" << c.dev_id << " | " << c.board_type
                  << " | PCI=" << c.pci_bdf
                  << " | Temp=" << std::fixed << std::setprecision(1) << c.temp_c << " C"
                  << " | Power=" << c.power_w << " W"
                  << " | AICLK=" << std::setprecision(0) << c.aiclk_mhz << " MHz"
                  << " | V=" << std::setprecision(3) << c.voltage_v << " V"
                  << " | I=" << std::setprecision(1) << c.current_a << " A"
                  << " | AER=" << c.aer_total << "\n";
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

void write_quasispecies_json(const std::string& path, const QuasispeciesSweepResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"num_genotypes\": " << r.num_genotypes << ",\n"
      << "  \"seq_length\": " << r.seq_length << ",\n"
      << "  \"master_superiority_sigma\": " << r.master_superiority_sigma << ",\n"
      << "  \"theoretical_error_threshold\": " << r.theoretical_error_threshold << ",\n"
      << "  \"empirical_error_threshold\": " << r.empirical_error_threshold << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"curve\": [\n";
    for (size_t i = 0; i < r.curve.size(); ++i) {
        const auto& pt = r.curve[i];
        f << "    {\"mu\": " << pt.mutation_rate
          << ", \"master_fraction\": " << pt.master_fraction
          << ", \"mean_fitness\": " << pt.mean_fitness
          << ", \"shannon_diversity\": " << pt.shannon_diversity
          << ", \"mean_hamming\": " << pt.mean_hamming_from_master
          << ", \"error_catastrophe\": " << (pt.error_catastrophe ? "true" : "false")
          << "}" << (i + 1 < r.curve.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

void write_autocat_json(const std::string& path, const AutocatalyticResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"num_species\": " << r.num_species << ",\n"
      << "  \"num_food\": " << r.num_food << ",\n"
      << "  \"catalysis_density\": " << r.catalysis_density << ",\n"
      << "  \"max_raf_size\": " << r.max_raf_size << ",\n"
      << "  \"max_caf_size\": " << r.max_caf_size << ",\n"
      << "  \"irr_raf_size\": " << r.irr_raf_size << ",\n"
      << "  \"has_self_sustaining_raf\": " << (r.has_self_sustaining_raf ? "true" : "false") << ",\n"
      << "  \"final_total_biomass\": " << r.final_total_biomass << ",\n"
      << "  \"autocatalytic_amplification\": " << r.autocatalytic_amplification << ",\n"
      << "  \"spectral_radius_proxy\": " << r.spectral_radius_proxy << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"biomass_trajectory\": [";
    for (size_t i = 0; i < r.biomass_trajectory.size(); ++i) {
        f << r.biomass_trajectory[i] << (i + 1 < r.biomass_trajectory.size() ? ", " : "");
    }
    f << "],\n  \"diversity_trajectory\": [";
    for (size_t i = 0; i < r.diversity_trajectory.size(); ++i) {
        f << r.diversity_trajectory[i] << (i + 1 < r.diversity_trajectory.size() ? ", " : "");
    }
    f << "]\n}\n";
}

void write_wetdry_json(const std::string& path, const WetDryEvolutionResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"population_size\": " << r.population_size << ",\n"
      << "  \"total_cycles\": " << r.total_cycles << ",\n"
      << "  \"hydrolysis_rate\": " << r.hydrolysis_rate << ",\n"
      << "  \"ligation_rate\": " << r.ligation_rate << ",\n"
      << "  \"mutation_rate\": " << r.mutation_rate << ",\n"
      << "  \"wet_temp_k\": " << r.wet_temp_k << ",\n"
      << "  \"dry_temp_k\": " << r.dry_temp_k << ",\n"
      << "  \"best_sequence_id\": \"" << json_escape(r.best_sequence_id) << "\",\n"
      << "  \"best_sequence\": \"" << json_escape(r.best_sequence) << "\",\n"
      << "  \"best_dot_bracket\": \"" << json_escape(r.best_dot_bracket) << "\",\n"
      << "  \"best_mfe_kcal\": " << r.best_mfe_kcal << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"history\": [\n";
    for (size_t i = 0; i < r.history.size(); ++i) {
        const auto& s = r.history[i];
        f << "    {\"cycle\": " << s.cycle
          << ", \"temp_k\": " << s.temperature_k
          << ", \"mean_length\": " << s.mean_length
          << ", \"length_std_dev\": " << s.length_std_dev
          << ", \"mean_gc\": " << s.mean_gc
          << ", \"mean_mfe_kcal\": " << s.mean_mfe_kcal
          << ", \"mean_paired_frac\": " << s.mean_paired_frac
          << ", \"mean_tm_c\": " << s.mean_tm_c
          << ", \"strand_release_eff\": " << s.strand_release_eff
          << ", \"symmetry_breaking_idx\": " << s.symmetry_breaking_idx
          << ", \"pop_entropy_bits\": " << s.pop_entropy_bits
          << ", \"top_motif_fraction\": " << s.top_motif_fraction
          << ", \"mean_fitness\": " << s.mean_fitness
          << ", \"ribozyme_candidates\": " << s.folded_ribozyme_candidates
          << ", \"active_protocells\": " << s.active_protocells
          << "}" << (i + 1 < r.history.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

void write_coop_race_json(const std::string& path, const CoopVsSelfishResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"steps\": " << r.steps << ",\n"
      << "  \"coop_species\": " << r.coop_species << ",\n"
      << "  \"selfish_species\": " << r.selfish_species << ",\n"
      << "  \"final_coop_biomass\": " << r.final_coop_biomass << ",\n"
      << "  \"final_selfish_biomass\": " << r.final_selfish_biomass << ",\n"
      << "  \"coop_advantage_ratio\": " << r.coop_advantage_ratio << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"coop_trajectory\": [";
    for (size_t i = 0; i < r.coop_trajectory.size(); ++i)
        f << r.coop_trajectory[i] << (i + 1 < r.coop_trajectory.size() ? ", " : "");
    f << "],\n  \"selfish_trajectory\": [";
    for (size_t i = 0; i < r.selfish_trajectory.size(); ++i)
        f << r.selfish_trajectory[i] << (i + 1 < r.selfish_trajectory.size() ? ", " : "");
    f << "]\n}\n";
}

void write_neutral_net_json(const std::string& path, const NeutralNetworkResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"focal_id\": \"" << json_escape(r.focal_id) << "\",\n"
      << "  \"focal_seq\": \"" << json_escape(r.focal_seq) << "\",\n"
      << "  \"focal_dot_bracket\": \"" << json_escape(r.focal_dot_bracket) << "\",\n"
      << "  \"focal_mfe_kcal\": " << r.focal_mfe_kcal << ",\n"
      << "  \"focal_mfe_prob\": " << r.focal_mfe_prob << ",\n"
      << "  \"neighbors_evaluated\": " << r.neighbors_evaluated << ",\n"
      << "  \"strict_neutral_count\": " << r.strict_neutral_count << ",\n"
      << "  \"near_neutral_count\": " << r.near_neutral_count << ",\n"
      << "  \"mutational_robustness\": " << r.mutational_robustness << ",\n"
      << "  \"unique_structures\": " << r.unique_structures << ",\n"
      << "  \"structural_evolvability\": " << r.structural_evolvability << ",\n"
      << "  \"mean_bp_distance\": " << r.mean_bp_distance << ",\n"
      << "  \"mean_delta_mfe_kcal\": " << r.mean_delta_mfe_kcal << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << "\n"
      << "}\n";
}

void write_evo_search_json(const std::string& path, const EvoSearchResult& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"experiment\": \"" << json_escape(r.experiment) << "\",\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"generations\": " << r.generations << ",\n"
      << "  \"seed_used\": " << r.seed_used << ",\n"
      << "  \"metric_label\": \"" << json_escape(r.metric_label) << "\",\n"
      << "  \"initial_score\": " << r.initial_score << ",\n"
      << "  \"best_score\": " << r.best_score << ",\n"
      << "  \"improvement_delta\": " << r.improvement_delta << ",\n"
      << "  \"best_summary\": \"" << json_escape(r.best_summary) << "\",\n"
      << "  \"best_sequence\": \"" << json_escape(r.best_sequence) << "\",\n"
      << "  \"best_dot_bracket\": \"" << json_escape(r.best_dot_bracket) << "\",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"score_trajectory\": [";
    for (size_t i = 0; i < r.score_trajectory.size(); ++i)
        f << r.score_trajectory[i] << (i + 1 < r.score_trajectory.size() ? ", " : "");
    f << "]\n}\n";
}

void write_monte_carlo_json(const std::string& path, const MonteCarloReport& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"experiment\": \"" << json_escape(r.experiment) << "\",\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"metric_name\": \"" << json_escape(r.metric_name) << "\",\n"
      << "  \"phase_criterion\": \"" << json_escape(r.phase_criterion) << "\",\n"
      << "  \"trials\": " << r.trials << ",\n"
      << "  \"base_seed\": " << r.base_seed << ",\n"
      << "  \"mean\": " << r.mean << ",\n"
      << "  \"std_dev\": " << r.std_dev << ",\n"
      << "  \"ci95_low\": " << r.ci95_low << ",\n"
      << "  \"ci95_high\": " << r.ci95_high << ",\n"
      << "  \"min\": " << r.min_val << ",\n"
      << "  \"p05\": " << r.p05 << ",\n"
      << "  \"median\": " << r.median << ",\n"
      << "  \"p95\": " << r.p95 << ",\n"
      << "  \"max\": " << r.max_val << ",\n"
      << "  \"phase_transition_prob\": " << r.phase_transition_prob << ",\n"
      << "  \"compute_ms\": " << r.compute_ms << ",\n"
      << "  \"hist_counts\": [";
    for (size_t i = 0; i < r.hist_counts.size(); ++i)
        f << r.hist_counts[i] << (i + 1 < r.hist_counts.size() ? ", " : "");
    f << "],\n  \"samples\": [";
    for (size_t i = 0; i < r.samples.size(); ++i)
        f << r.samples[i] << (i + 1 < r.samples.size() ? ", " : "");
    f << "]\n}\n";
}

void write_dna_saturation_json(const std::string& path, const DnaSaturationReport& r) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(4);
    f << "{\n"
      << "  \"backend\": \"" << json_escape(r.backend_name) << "\",\n"
      << "  \"dna_length\": " << r.dna_length << ",\n"
      << "  \"burst_iters\": " << r.burst_iters << ",\n"
      << "  \"total_ms\": " << r.total_ms << ",\n"
      << "  \"peak_mpairs_per_sec\": " << r.peak_mpairs_per_sec << ",\n"
      << "  \"peak_gbp_pairs_per_sec\": " << r.peak_gbp_pairs_per_sec << ",\n"
      << "  \"peak_tflops\": " << r.peak_tflops << ",\n"
      << "  \"peak_dna_fold_kseq_s\": " << r.peak_dna_fold_kseq_s << ",\n"
      << "  \"dual_scaling_efficiency\": " << r.dual_scaling_efficiency << ",\n"
      << "  \"saturation_ratio\": " << r.saturation_ratio << ",\n"
      << "  \"combined_power_w\": " << r.combined_power_w << ",\n"
      << "  \"mpairs_per_watt\": " << r.mpairs_per_watt << ",\n"
      << "  \"card0_load_temp_c\": " << r.card0_load_temp_c << ",\n"
      << "  \"card0_load_power_w\": " << r.card0_load_power_w << ",\n"
      << "  \"card0_load_aiclk_mhz\": " << r.card0_load_aiclk_mhz << ",\n"
      << "  \"card1_load_temp_c\": " << r.card1_load_temp_c << ",\n"
      << "  \"card1_load_power_w\": " << r.card1_load_power_w << ",\n"
      << "  \"card1_load_aiclk_mhz\": " << r.card1_load_aiclk_mhz << ",\n"
      << "  \"aer_errors\": " << r.aer_errors << ",\n"
      << "  \"ramp\": [\n";
    for (size_t i = 0; i < r.ramp.size(); ++i) {
        const auto& p = r.ramp[i];
        f << "    {\"n\": " << p.batch_n << ", \"pairs\": " << p.dna_pairs
          << ", \"ms\": " << p.compute_ms << ", \"mpairs_s\": " << p.mpairs_per_sec
          << ", \"gbp_s\": " << p.gbp_pairs_per_sec << ", \"gflops\": " << p.gflops << "}"
          << (i + 1 < r.ramp.size() ? ",\n" : "\n");
    }
    f << "  ],\n  \"workloads\": [\n";
    for (size_t i = 0; i < r.workloads.size(); ++i) {
        const auto& w = r.workloads[i];
        f << "    {\"workload\": \"" << json_escape(w.workload) << "\", \"unit\": \"" << json_escape(w.unit_label)
          << "\", \"n\": " << w.batch_n << ", \"rate\": " << w.primary_rate
          << ", \"gbp_s\": " << w.gbp_per_sec << ", \"gflops\": " << w.gflops
          << ", \"ms\": " << w.latency_ms << ", \"per_watt\": " << w.rate_per_watt << "}"
          << (i + 1 < r.workloads.size() ? ",\n" : "\n");
    }
    f << "  ],\n  \"devices\": [\n";
    for (size_t i = 0; i < r.devices.size(); ++i) {
        const auto& d = r.devices[i];
        f << "    {\"device\": \"" << json_escape(d.device_label) << "\", \"cores\": " << d.cores
          << ", \"mpairs_s\": " << d.peak_mpairs_s << ", \"gbp_s\": " << d.peak_gbp_s
          << ", \"gflops\": " << d.peak_gflops << ", \"power_w\": " << d.power_w
          << ", \"temp_c\": " << d.temp_c << ", \"aiclk_mhz\": " << d.aiclk_mhz
          << ", \"speedup\": " << d.speedup_vs_cpu << "}"
          << (i + 1 < r.devices.size() ? ",\n" : "\n");
    }
    f << "  ]\n}\n";
}

void write_kernels_json(const std::string& path, const std::vector<KernelBenchResult>& kb) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "[\n";
    for (size_t i = 0; i < kb.size(); ++i) {
        const auto& r = kb[i];
        f << "  {\"kernel\": \"" << json_escape(r.kernel_name)
          << "\", \"card\": \"" << json_escape(r.card_name)
          << "\", \"rows\": " << r.rows << ", \"cols\": " << r.cols
          << ", \"cores_used\": " << r.cores_used << ", \"total_cores\": " << r.total_cores
          << ", \"unfused_us\": " << r.unfused_us << ", \"fused_us\": " << r.fused_us
          << ", \"speedup\": " << r.speedup << ", \"pcc\": " << r.pcc
          << ", \"rmse\": " << r.rmse << ", \"max_abs_err\": " << r.max_abs_err
          << "}" << (i + 1 < kb.size() ? "," : "") << "\n";
    }
    f << "]\n";
}

int run_audit(CardSelectMode mode, const std::string& kdir) {
    std::cout << "=== tt-abiogenesis Biophysical & Silicon Parity Audit ===\n";
    bool all_ok = true;
    auto check = [&](const std::string& name, bool cond, const std::string& detail) {
        std::cout << "  [" << (cond ? "PASS" : "FAIL") << "] " << std::left << std::setw(42) << name << " | " << detail << "\n";
        if (!cond) all_ok = false;
    };

    // 1. FASTA & Codec invariants
    auto pool = generate_prebiotic_pool(64, 64, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, 42);
    check("Prebiotic pool synthesis (64x64 RNA)", pool.size() == 64 && pool[0].length() == 64,
          "GC[0]=" + std::to_string(pool[0].gc_content()));

    // 2. Folding invariants (Turner 2004 stacking + McCaskill ensemble partition function!)
    auto hp = make_sequence_from_str("perfect_hairpin", "GGGGCCCCAAAAGGGGCCCC", PolymerKind::RNA);
    auto hp_fold = fold_sequence_cpu(hp, TEMP_AMBIENT_K);
    check("Turner/Zuker hairpin + McCaskill PF",
          hp_fold.paired_bases >= 12 && hp_fold.mfe_kcal < -15.0 &&
          hp_fold.ensemble_fe_kcal <= hp_fold.mfe_kcal + 1e-6 &&
          hp_fold.mfe_probability > 0.0 && hp_fold.mfe_probability <= 1.0,
          "MFE=" + std::to_string(hp_fold.mfe_kcal) + ", G_ens=" + std::to_string(hp_fold.ensemble_fe_kcal) +
          ", p_MFE=" + std::to_string(hp_fold.mfe_probability) + ", db=" + hp_fold.dot_bracket);

    // 2b. Vaidya et al. (2012) Cooperative Cross-Catalytic Network outcompetes Selfish Loops
    auto coop_cpu = run_coop_vs_selfish_cpu(16, 16, 120, 0.08f);
    check("Vaidya (2012) Coop-vs-Selfish advantage",
          coop_cpu.coop_advantage_ratio > 1.25 && coop_cpu.final_coop_biomass > coop_cpu.final_selfish_biomass,
          "coop/selfish=" + std::to_string(coop_cpu.coop_advantage_ratio) + "x");

    // 2c. Schuster et al. (1994) RNA Neutral Network robustness & evolvability
    auto nn_cpu = run_neutral_network_cpu(hp, TEMP_AMBIENT_K, 60, 1994);
    check("Schuster (1994) Neutral-Net robustness",
          nn_cpu.neighbors_evaluated == 60 && nn_cpu.mutational_robustness > 0.20 && nn_cpu.unique_structures >= 1,
          "rho=" + std::to_string(nn_cpu.mutational_robustness) +
          ", eps=" + std::to_string(nn_cpu.structural_evolvability) +
          ", mean_d_bp=" + std::to_string(nn_cpu.mean_bp_distance));

    // 3. Quasispecies error catastrophe invariant (master survives at mu=0, collapses at high mu)
    auto qs_cloud = generate_quasispecies_cloud(64, 40, PolymerKind::RNA, 1971);
    auto qs_cpu = run_quasispecies_sweep_cpu(qs_cloud, 10.0, 60, {0.0, 0.02, 0.05, 0.10, 0.20});
    check("Eigen error catastrophe phase transition",
          qs_cpu.curve.front().master_fraction > 0.90 && qs_cpu.curve.back().master_fraction < 0.08,
          "mu=0 -> " + std::to_string(qs_cpu.curve.front().master_fraction) +
          ", mu=0.20 -> " + std::to_string(qs_cpu.curve.back().master_fraction));

    // 4. Kauffman RAF percolation invariant (density=0 -> no RAF, high density -> RAF emerges)
    auto ac_low  = run_autocatalytic_sim_cpu(pool, 0.0,  60, 0.05f, 1986);
    auto ac_high = run_autocatalytic_sim_cpu(pool, 0.25, 60, 0.05f, 1986);
    check("Kauffman RAF percolation transition",
          !ac_low.has_self_sustaining_raf && ac_high.has_self_sustaining_raf &&
          ac_high.final_total_biomass > ac_low.final_total_biomass,
          "RAF(p=0)=" + std::to_string(ac_low.max_raf_size) +
          ", RAF(p=0.25)=" + std::to_string(ac_high.max_raf_size));

    // 5. Homology & Smith-Waterman invariant (identical copy gets cosine ~1.0 & high SW)
    std::vector<SequenceRecord> hom_pool = pool;
    hom_pool[1] = hom_pool[0];
    hom_pool[1].id = "exact_clone_0";
    auto hm_cpu = run_homology_search_cpu(hom_pool, 3, 0.55f, 5);
    check("k-mer homology + Smith-Waterman exact clone",
          !hm_cpu.top_hits.empty() && hm_cpu.top_hits[0].kmer_cosine > 0.999f && hm_cpu.top_hits[0].sw_identity > 0.999,
          "top_cos=" + std::to_string(hm_cpu.top_hits.empty() ? 0.0f : hm_cpu.top_hits[0].kmer_cosine) +
          ", SW=" + std::to_string(hm_cpu.top_hits.empty() ? 0 : hm_cpu.top_hits[0].sw_score));

    // 6. Silicon Parity Checks (when compiled with TT_METAL_ENABLED and hardware present)
    if (TTAbioBackend::compiled_with_tt_metal() && mode != CardSelectMode::CpuOnly) {
        TTAbioBackend be;
        init_backend_for_mode(be, mode, kdir);
        if (be.is_ready()) {
            std::cout << "  [INFO] Active Silicon Backend: " << be.describe() << "\n";

            // 6a. All 4 Custom RISC-V Tensix Kernels PCC > 0.995 on all cards
            auto kb = be.benchmark_custom_kernels(256, 256);
            double min_pcc = 1.0;
            for (const auto& r : kb) {
                min_pcc = std::min(min_pcc, r.pcc);
                check("RISC-V Kernel " + r.kernel_name + " [" + r.card_name + "]",
                      r.pcc > 0.995 && std::isfinite(r.rmse),
                      "PCC=" + std::to_string(r.pcc) + ", speedup=" + std::to_string(r.speedup) + "x");
            }

            // 6b. Silicon vs CPU Folding Boltzmann partition parity
            std::vector<SequenceRecord> fsub(pool.begin(), pool.begin() + 16);
            auto f_cpu = std::vector<FoldingResult>{};
            for (const auto& s : fsub) f_cpu.push_back(fold_sequence_cpu(s, TEMP_AMBIENT_K));
            DualRunTelemetry tel;
            auto f_tt = be.fold_batch(fsub, TEMP_AMBIENT_K, &tel);
            std::vector<float> z_cpu, z_tt;
            for (size_t i = 0; i < fsub.size(); ++i) {
                z_cpu.push_back(static_cast<float>(f_cpu[i].boltzmann_partition_sum));
                z_tt.push_back(static_cast<float>(f_tt[i].boltzmann_partition_sum));
            }
            double z_pcc = compute_pcc(z_cpu, z_tt);
            check("Module 1 BP-Fold Silicon-vs-CPU parity", z_pcc > 0.995,
                  "Boltzmann Z PCC=" + std::to_string(z_pcc) +
                  ", split=" + std::to_string(tel.items_card0) + "/" + std::to_string(tel.items_card1));

            // 6c. Silicon vs CPU Quasispecies parity
            auto qs_tt = be.run_quasispecies_sweep(qs_cloud, 10.0, 60, {0.0, 0.02, 0.05, 0.10, 0.20}, &tel);
            std::vector<float> mf_cpu, mf_tt;
            for (size_t i = 0; i < qs_cpu.curve.size(); ++i) {
                mf_cpu.push_back(static_cast<float>(qs_cpu.curve[i].master_fraction));
                mf_tt.push_back(static_cast<float>(qs_tt.curve[i].master_fraction));
            }
            double qs_pcc = compute_pcc(mf_cpu, mf_tt);
            check("Module 2 Eigen-QS Silicon-vs-CPU parity", qs_pcc > 0.995,
                  "Master-frac curve PCC=" + std::to_string(qs_pcc));

            // 6d. Silicon vs CPU Kauffman Autocatalytic ODE parity
            auto ac_tt = be.run_autocatalytic_sim(pool, 0.25, 60, 0.05f, 1986, &tel);
            std::vector<float> bm_cpu(ac_high.biomass_trajectory.begin(), ac_high.biomass_trajectory.end());
            std::vector<float> bm_tt(ac_tt.biomass_trajectory.begin(), ac_tt.biomass_trajectory.end());
            double ac_pcc = compute_pcc(bm_cpu, bm_tt);
            check("Module 3 Kauffman-RAF Silicon-vs-CPU parity", ac_pcc > 0.995,
                  "Biomass trajectory PCC=" + std::to_string(ac_pcc));

            // 6e. Silicon vs CPU Homology Search parity (single-buffer D2H filtered reconstruction)
            auto hm_tt = be.run_homology_search(hom_pool, 3, 0.55f, 5, &tel);
            double hit_ratio = (hm_cpu.pairs_above_threshold > 0)
                ? (static_cast<double>(hm_tt.pairs_above_threshold) / static_cast<double>(hm_cpu.pairs_above_threshold))
                : 1.0;
            check("Module 4 Kmer-Homology Silicon-vs-CPU parity",
                  hit_ratio > 0.90 && hit_ratio < 1.10 &&
                  !hm_tt.top_hits.empty() && hm_tt.top_hits[0].kmer_cosine > 0.99f &&
                  hm_tt.top_hits[0].sw_score == hm_cpu.top_hits[0].sw_score,
                  "hit_ratio=" + std::to_string(hit_ratio) +
                  ", top_cos=" + std::to_string(hm_tt.top_hits.empty() ? 0.0f : hm_tt.top_hits[0].kmer_cosine) +
                  ", split_rows=" + std::to_string(tel.items_card0) + "/" + std::to_string(tel.items_card1));

            // 6f. Silicon vs CPU Vaidya Coop-vs-Selfish Race parity (RISC-V Kernel #3)
            auto coop_tt = be.run_coop_vs_selfish(16, 16, 120, 0.08f, &tel);
            std::vector<float> cc_cpu(coop_cpu.coop_trajectory.begin(), coop_cpu.coop_trajectory.end());
            std::vector<float> cc_tt(coop_tt.coop_trajectory.begin(), coop_tt.coop_trajectory.end());
            double coop_pcc = compute_pcc(cc_cpu, cc_tt);
            check("Module 3C Vaidya Coop-vs-Selfish Silicon parity",
                  coop_pcc > 0.995 && coop_tt.coop_advantage_ratio > 1.25,
                  "PCC=" + std::to_string(coop_pcc) + ", ratio=" + std::to_string(coop_tt.coop_advantage_ratio) + "x");

            // 6g. Silicon vs CPU Module 6 Neutral-Net parity (Dual-Card 196c)
            auto nn_tt = be.run_neutral_network(hp, TEMP_AMBIENT_K, 60, 1994, &tel);
            check("Module 6 Neutral-Net Silicon-vs-CPU parity",
                  std::abs(nn_tt.mutational_robustness - nn_cpu.mutational_robustness) < 1e-6 &&
                  nn_tt.unique_structures == nn_cpu.unique_structures,
                  "rho=" + std::to_string(nn_tt.mutational_robustness) +
                  ", split=" + std::to_string(tel.items_card0) + "/" + std::to_string(tel.items_card1));

            // 6h. Zero PCIe AER errors check
            uint64_t aer_delta = (tel.card0_end.aer_total - tel.card0_start.aer_total)
                               + (tel.card1_end.aer_total - tel.card1_start.aer_total);
            check("Zero PCIe AER errors during silicon run", aer_delta == 0,
                  "AER delta=" + std::to_string(aer_delta));
        }
    }

    std::cout << "=== Audit Summary: " << (all_ok ? "ALL CHECKS PASSED" : "FAILURES DETECTED") << " ===\n";
    return all_ok ? 0 : 1;
}

int run_bench_suite(const std::string& out_dir, const std::string& kdir) {
    std::filesystem::create_directories(out_dir);
    std::cout << "=== tt-abiogenesis Full Dual-Grayskull Research & Benchmark Suite ===\n";
    print_hw_info();

    TTAbioBackend be;
    bool has_tt = TTAbioBackend::compiled_with_tt_metal() && be.init(0, true, kdir);
    if (has_tt) {
        std::cout << "\nInitialized Silicon Backend: " << be.describe() << "\n";
    } else {
        std::cout << "\nRunning in CPU-only mode.\n";
    }

    // 1. Generate and save canonical prebiotic RNA/DNA FASTA datasets
    auto rna_pool = generate_prebiotic_pool(1024, 64, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, 20261219);
    save_fasta_file(out_dir + "/prebiotic_rna_1024.fasta", rna_pool);
    auto dna_pool = generate_prebiotic_pool(512, 64, PrebioticPoolType::HydrothermalGCRich, PolymerKind::DNA, 20261220);
    save_fasta_file(out_dir + "/hydrothermal_dna_512.fasta", dna_pool);

    // 2. Benchmark all 4 Custom RISC-V Tensix L1 Kernels on both cards (512x512 = 256 tiles!)
    if (has_tt) {
        std::cout << "\n[1/6] Benchmarking 4 Custom RISC-V Tensix L1 Kernels (512x512)...\n";
        auto kb = be.benchmark_custom_kernels(512, 512);
        write_kernels_json(out_dir + "/kernel_benchmarks.json", kb);
        for (const auto& r : kb) {
            std::cout << "  " << std::left << std::setw(18) << r.kernel_name
                      << " | " << std::setw(22) << r.card_name
                      << " | unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << r.unfused_us << " us"
                      << " | fused=" << std::setw(7) << r.fused_us << " us"
                      << " | speedup=" << std::setprecision(2) << r.speedup << "x"
                      << " | PCC=" << std::setprecision(6) << r.pcc << "\n";
        }
    }

    // 3. Eigen Quasispecies Error Catastrophe Sweep (256 genotypes, L=48, sigma=10.0)
    std::cout << "\n[2/6] Running Eigen Quasispecies Error Catastrophe Sweep (N=256, L=48)...\n";
    auto qs_cloud = generate_quasispecies_cloud(256, 48, PolymerKind::RNA, 1971);
    std::vector<double> mus;
    for (int i = 0; i <= 20; ++i) mus.push_back(0.14 * static_cast<double>(i) / 20.0);
    DualRunTelemetry qs_tel;
    if (has_tt) be.set_active_mode(be.is_dual_card() ? CardSelectMode::DualBoth : CardSelectMode::Card0Only);
    auto qs_res = be.run_quasispecies_sweep(qs_cloud, 10.0, 75, mus, &qs_tel);
    write_quasispecies_json(out_dir + "/quasispecies_sweep.json", qs_res);
    std::cout << "  Backend: " << qs_res.backend_name
              << " | Theoretical mu_crit=" << std::fixed << std::setprecision(4) << qs_res.theoretical_error_threshold
              << " | Empirical mu_crit=" << qs_res.empirical_error_threshold
              << " | Time=" << std::setprecision(1) << qs_res.compute_ms << " ms\n";

    // 4. Kauffman RAF / CAF / irrRAF Percolation Sweep + Vaidya Coop-vs-Selfish Race
    std::cout << "\n[3/8] Running Kauffman RAF/CAF/irrRAF Percolation Sweep (N=128, 13 densities, Dual-Card)...\n";
    auto raf_pool = generate_prebiotic_pool(128, 48, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, 1986);
    {
        std::ofstream f(out_dir + "/kauffman_raf_sweep.csv");
        f << "density,max_raf_size,max_caf_size,irr_raf_size,has_raf,final_biomass,amplification,spectral_radius,compute_ms,backend\n";
        std::vector<double> ps = {0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24};
        DualRunTelemetry raf_tel;
        auto raf_all = be.run_autocatalytic_sweep(raf_pool, ps, 100, 0.05f, 1986, &raf_tel);
        AutocatalyticResult sample_raf;
        for (size_t i = 0; i < ps.size(); ++i) {
            const auto& r = raf_all[i];
            if (std::abs(ps[i] - 0.12) < 1e-6) sample_raf = r;
            f << std::fixed << std::setprecision(6)
              << ps[i] << "," << r.max_raf_size << "," << r.max_caf_size << "," << r.irr_raf_size << ","
              << (r.has_self_sustaining_raf ? 1 : 0) << ","
              << r.final_total_biomass << "," << r.autocatalytic_amplification << ","
              << r.spectral_radius_proxy << "," << r.compute_ms << ",\"" << r.backend_name << "\"\n";
            std::cout << "  p=" << std::setw(4) << std::setprecision(2) << ps[i]
                      << " | RAF=" << std::setw(3) << r.max_raf_size
                      << " | CAF=" << std::setw(3) << r.max_caf_size
                      << " | irrRAF=" << std::setw(2) << r.irr_raf_size
                      << " | biomass=" << r.final_total_biomass << "\n";
        }
        std::cout << "  Dual-Card Sweep Total: " << std::fixed << std::setprecision(1) << raf_tel.total_ms
                  << " ms (split=" << raf_tel.items_card0 << "/" << raf_tel.items_card1 << " densities)\n";
        write_autocat_json(out_dir + "/kauffman_raf_p012.json", sample_raf);
    }

    // 4b. Vaidya et al. (2012) Cooperative Cross-Catalytic vs Selfish Race on Grayskull Kernel #3
    std::cout << "\n[4/8] Running Eigen-Schuster (1977) / Vaidya (2012) Coop-vs-Selfish Race...\n";
    {
        DualRunTelemetry cr_tel;
        auto cr = be.run_coop_vs_selfish(16, 16, 120, 0.08f, &cr_tel);
        write_coop_race_json(out_dir + "/coop_vs_selfish.json", cr);
        std::cout << "  Backend: " << cr.backend_name
                  << " | Coop=" << std::fixed << std::setprecision(2) << cr.final_coop_biomass
                  << " vs Selfish=" << cr.final_selfish_biomass
                  << " | Advantage=" << cr.coop_advantage_ratio << "x (" << cr.compute_ms << " ms)\n";
    }

    // 5. Dual-Card vs Single-Card vs CPU All-vs-All Homology Scaling Benchmark (N = 256, 512, 1024, 2048, 4096)
    std::cout << "\n[4/6] Running All-vs-All 4-mer (256-D) Homology Scaling (CPU vs Card0 e150 vs Card1 e75 vs Dual 196c)...\n";
    {
        std::ofstream f(out_dir + "/homology_scaling.csv");
        f << "num_sequences,kmer_k,mode,total_ms,silicon_ms,compute_only_ms,mpairs_per_sec,compute_mpairs_per_sec,pairs_above_tau,card0_rows,card1_rows,c0_temp_c,c0_power_w,c1_temp_c,c1_power_w\n";
        std::vector<uint32_t> sizes = {256, 512, 1024, 2048, 4096};
        for (uint32_t N : sizes) {
            auto sp = generate_prebiotic_pool(N, 64, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, 9000 + N);
            double total_pairs_m = (static_cast<double>(N) * (N - 1) * 0.5) / 1e6;

            std::vector<std::pair<std::string, CardSelectMode>> modes;
            modes.push_back({"cpu_fp32", CardSelectMode::CpuOnly});
            if (has_tt) {
                modes.push_back({"card0_e150_108c", CardSelectMode::Card0Only});
                if (be.is_dual_card()) {
                    modes.push_back({"card1_e75_88c", CardSelectMode::Card1Only});
                    modes.push_back({"dual_196c_58_42", CardSelectMode::DualBoth});
                }
            }
            for (const auto& [mname, mmode] : modes) {
                be.set_active_mode(mmode);
                DualRunTelemetry tel;
                // Warmup 1 pass for silicon modes so steady-state throughput excludes one-time JIT compile
                if (mmode != CardSelectMode::CpuOnly) {
                    (void)be.run_homology_search(sp, 4, 0.45f, 10, nullptr);
                }
                auto r = be.run_homology_search(sp, 4, 0.45f, 10, &tel);
                double use_ms  = (mmode == CardSelectMode::CpuOnly) ? r.compute_ms : tel.silicon_ms;
                double comp_ms = (mmode == CardSelectMode::CpuOnly) ? r.compute_ms : tel.compute_only_ms;
                double mpps      = (use_ms  > 1e-6) ? (total_pairs_m / (use_ms  / 1000.0)) : 0.0;
                double comp_mpps = (comp_ms > 1e-6) ? (total_pairs_m / (comp_ms / 1000.0)) : 0.0;
                f << N << ",4," << mname << "," << std::fixed << std::setprecision(3)
                  << r.compute_ms << "," << tel.silicon_ms << "," << comp_ms << "," << mpps << "," << comp_mpps << ","
                  << r.pairs_above_threshold << "," << tel.items_card0 << "," << tel.items_card1 << ","
                  << tel.card0_end.temp_c << "," << tel.card0_end.power_w << ","
                  << tel.card1_end.temp_c << "," << tel.card1_end.power_w << "\n";
                std::cout << "  N=" << std::setw(4) << N << " | " << std::left << std::setw(16) << mname
                          << " | total=" << std::right << std::setw(8) << std::setprecision(2) << r.compute_ms << " ms"
                          << " | compute=" << std::setw(6) << comp_ms << " ms"
                          << " | " << std::setw(7) << std::setprecision(1) << comp_mpps << " Mpairs/s (comp)"
                          << " | " << std::setw(6) << mpps << " Mpairs/s (e2e)\n";
            }
        }
    }

    // 6. Folding Free Energy vs GC Content & Temperature Sweep (Dual-Card Silicon)
    std::cout << "\n[5/6] Running BP-Fold Thermal & GC Stability Analysis (128 RNA oligomers x 3 temps)...\n";
    {
        if (has_tt) be.set_active_mode(be.is_dual_card() ? CardSelectMode::DualBoth : CardSelectMode::Card0Only);
        std::vector<SequenceRecord> fpool(rna_pool.begin(), rna_pool.begin() + 128);
        std::ofstream f(out_dir + "/folding_thermal.csv");
        f << "seq_id,pool_desc,length,gc_content,entropy_bits,temp_k,mfe_kcal,paired_frac,stem_loops,boltzmann_z\n";
        for (double T : {278.15, 298.15, 353.15}) {
            DualRunTelemetry tel;
            auto fres = be.fold_batch(fpool, T, &tel);
            double avg_mfe = 0.0, avg_pf = 0.0;
            for (size_t i = 0; i < fpool.size(); ++i) {
                avg_mfe += fres[i].mfe_kcal;
                avg_pf  += fres[i].paired_fraction;
                f << fpool[i].id << "," << fpool[i].description << "," << fpool[i].length() << ","
                  << std::fixed << std::setprecision(4)
                  << fpool[i].gc_content() << "," << fpool[i].shannon_entropy_bits() << ","
                  << T << "," << fres[i].mfe_kcal << "," << fres[i].paired_fraction << ","
                  << fres[i].stem_loop_count << "," << std::setprecision(2) << fres[i].boltzmann_partition_sum << "\n";
            }
            std::cout << "  T=" << std::fixed << std::setprecision(1) << T << " K"
                      << " | avg_MFE=" << std::setprecision(2) << (avg_mfe / fpool.size()) << " kcal/mol"
                      << " | avg_paired=" << std::setprecision(3) << (avg_pf / fpool.size())
                      << " | time=" << std::setprecision(1) << tel.total_ms << " ms"
                      << " | split=" << tel.items_card0 << "/" << tel.items_card1 << "\n";
        }
    }

    // 7. Prebiotic Wet-Dry Thermal Cycling Evolution Experiment (32 cycles, pop=64 on Dual Grayskull 196c!)
    std::cout << "\n[6/6] Running Prebiotic Wet-Dry Thermal Cycling Evolution (pop=64, 32 cycles on Dual Grayskull)...\n";
    if (has_tt) be.set_active_mode(be.is_dual_card() ? CardSelectMode::DualBoth : CardSelectMode::Card0Only);
    auto wd_init = generate_prebiotic_pool(64, 36, PrebioticPoolType::RandomUniform, PolymerKind::RNA, 2026);
    DualRunTelemetry wd_tel;
    auto wd_res = be.run_wet_dry_evolution(wd_init, 32, 0.14, 0.16, 0.012, 308.15, 353.15, 2026, &wd_tel);
    write_wetdry_json(out_dir + "/wetdry_evolution.json", wd_res);
    if (!wd_res.history.empty()) {
        std::cout << "  Backend: " << wd_res.backend_name << " | time=" << std::fixed << std::setprecision(1) << wd_res.compute_ms
                  << " ms (evals split=" << wd_tel.items_card0 << "/" << wd_tel.items_card1 << ")\n"
                  << "  Start: mean_len=" << std::setprecision(1) << wd_res.history.front().mean_length
                  << ", GC=" << std::setprecision(3) << wd_res.history.front().mean_gc
                  << ", MFE=" << std::setprecision(2) << wd_res.history.front().mean_mfe_kcal << " kcal/mol\n"
                  << "  Final: mean_len=" << std::setprecision(1) << wd_res.history.back().mean_length
                  << ", GC=" << std::setprecision(3) << wd_res.history.back().mean_gc
                  << ", MFE=" << std::setprecision(2) << wd_res.history.back().mean_mfe_kcal << " kcal/mol"
                  << ", ribozyme_cands=" << wd_res.history.back().folded_ribozyme_candidates << "/" << wd_res.population_size << "\n"
                  << "  Best Evolved Oligomer (" << wd_res.best_mfe_kcal << " kcal/mol):\n"
                  << "    SEQ: " << wd_res.best_sequence << "\n"
                  << "    STR: " << wd_res.best_dot_bracket << "\n";
    }

    // 8. Schuster et al. (1994) RNA Neutral Network Robustness/Evolvability on Dual Grayskull (196c)
    std::cout << "\n[8/8] Running Schuster (1994) RNA Neutral-Net Explorer (120 1-mutants on Dual Grayskull)...\n";
    {
        if (has_tt) be.set_active_mode(be.is_dual_card() ? CardSelectMode::DualBoth : CardSelectMode::Card0Only);
        SequenceRecord focal = make_sequence_from_str(
            "proto_ribo_hairpin",
            "GGCCGCGAUUGCGGCCAAAAGGCCGCGAUUGCGGCCAAAG",
            PolymerKind::RNA, "double_stem_gnra_tetraloop");
        DualRunTelemetry nn_tel;
        auto nn = be.run_neutral_network(focal, TEMP_AMBIENT_K, 120, 1994, &nn_tel);
        write_neutral_net_json(out_dir + "/neutral_network.json", nn);
        std::cout << "  Backend: " << nn.backend_name
                  << " | MFE=" << std::fixed << std::setprecision(2) << nn.focal_mfe_kcal
                  << " | p_MFE=" << std::setprecision(3) << nn.focal_mfe_prob
                  << " | rho=" << nn.mutational_robustness
                  << " | eps=" << nn.structural_evolvability
                  << " | unique_folds=" << nn.unique_structures
                  << " | mean_d_bp=" << std::setprecision(2) << nn.mean_bp_distance
                  << " | " << std::setprecision(1) << nn.compute_ms << " ms (split="
                  << nn_tel.items_card0 << "/" << nn_tel.items_card1 << ")\n";
    }

    std::cout << "\n=== Full Research Suite Complete! Outputs written to " << out_dir << "/ ===\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string cmd  = argv[1];
    const std::string kdir = get_arg(argc, argv, "--kernels", "kernels");

    try {
        if (cmd == "hw-info") {
            print_hw_info();
            return 0;
        }
        if (cmd == "gen-fasta") {
            std::string out = get_arg(argc, argv, "--out", "data/prebiotic_pool.fasta");
            uint32_t count  = get_u32(argc, argv, "--count", 256);
            uint32_t len    = get_u32(argc, argv, "--len", 64);
            auto pool_t     = parse_pool(get_arg(argc, argv, "--pool", "mixed"));
            auto kind       = parse_kind(get_arg(argc, argv, "--kind", "rna"));
            auto seqs       = generate_prebiotic_pool(count, len, pool_t, kind);
            std::filesystem::path p(out);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            save_fasta_file(out, seqs);
            std::cout << "Generated " << seqs.size() << " " << polymer_kind_str(kind)
                      << " sequences (len=" << len << ") -> " << out << "\n";
            return 0;
        }
        if (cmd == "fold") {
            std::string fasta = get_arg(argc, argv, "--fasta", "");
            double temp_k     = get_f64(argc, argv, "--temp", TEMP_AMBIENT_K);
            auto mode         = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed     = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 20261219ULL);
            auto kind         = parse_kind(get_arg(argc, argv, "--kind", "rna"));

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                DualRunTelemetry tel;
                auto er = be.run_evo_search(ExperimentTarget::Fold, get_u32(argc, argv, "--gens", 30), seed, temp_k, kind, &tel);
                std::cout << "BP-Fold EvoSearch [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | init=" << std::fixed << std::setprecision(2) << er.initial_score
                          << " -> best=" << er.best_score << " (+" << er.improvement_delta << ")"
                          << " | " << er.best_summary << " | " << er.compute_ms << " ms\n"
                          << "  Best SEQ: " << er.best_sequence << "\n  Best STR: " << er.best_dot_bracket << "\n";
                return 0;
            }
            uint64_t eff_seed = resolve_seed(seed);
            std::vector<SequenceRecord> seqs = fasta.empty()
                ? generate_prebiotic_pool(get_u32(argc, argv, "--count", 32), get_u32(argc, argv, "--len", 64),
                                          PrebioticPoolType::MixedPrebioticSoup, kind, eff_seed)
                : load_fasta_file(fasta);

            DualRunTelemetry tel;
            auto res = be.fold_batch(seqs, temp_k, &tel);
            std::cout << "BP-Fold [" << tel.mode_name << "] | seed=" << eff_seed << " | N=" << res.size()
                      << " | T=" << temp_k << " K | time=" << std::fixed << std::setprecision(2)
                      << tel.total_ms << " ms | split=" << tel.items_card0 << "/" << tel.items_card1 << "\n";
            for (size_t i = 0; i < std::min<size_t>(res.size(), 5); ++i) {
                std::cout << "  " << res[i].seq_id << " | MFE=" << res[i].mfe_kcal
                          << " | p_MFE=" << std::setprecision(3) << res[i].mfe_probability
                          << " | paired=" << std::setprecision(1) << (res[i].paired_fraction * 100.0) << "% | loops=" << res[i].stem_loop_count
                          << " | " << res[i].dot_bracket << "\n";
            }
            return 0;
        }
        if (cmd == "quasispecies") {
            uint32_t N    = get_u32(argc, argv, "--genotypes", 128);
            uint32_t L    = get_u32(argc, argv, "--len", 48);
            double sigma  = get_f64(argc, argv, "--sigma", 10.0);
            uint32_t gens = get_u32(argc, argv, "--gens", 75);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 1971ULL);
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                auto er = be.run_evo_search(ExperimentTarget::Quasispecies, 16, seed);
                if (!j.empty()) write_evo_search_json(j, er);
                std::cout << "Eigen-QS EvoSearch [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | " << er.best_summary << " | " << std::fixed << std::setprecision(1) << er.compute_ms << " ms\n";
                return 0;
            }
            auto cloud = generate_quasispecies_cloud(N, L, PolymerKind::RNA, resolve_seed(seed));
            DualRunTelemetry tel;
            auto r = be.run_quasispecies_sweep(cloud, sigma, gens, {}, &tel);
            if (!j.empty()) write_quasispecies_json(j, r);
            std::cout << "Eigen-QS [" << r.backend_name << "] | N=" << N << " L=" << L
                      << " | theo_mu=" << std::fixed << std::setprecision(4) << r.theoretical_error_threshold
                      << " | emp_mu=" << r.empirical_error_threshold
                      << " | time=" << std::setprecision(2) << r.compute_ms << " ms\n";
            return 0;
        }
        if (cmd == "autocat") {
            uint32_t N    = get_u32(argc, argv, "--species", 128);
            uint32_t L    = get_u32(argc, argv, "--len", 48);
            double p      = get_f64(argc, argv, "--density", 0.12);
            uint32_t stp  = get_u32(argc, argv, "--steps", 100);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 1986ULL);
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                auto er = be.run_evo_search(ExperimentTarget::Raf, 18, seed);
                if (!j.empty()) write_evo_search_json(j, er);
                std::cout << "Kauffman-RAF EvoSearch [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | init=" << er.initial_score << " -> best=" << er.best_score
                          << " | " << er.best_summary << " | " << std::fixed << std::setprecision(1) << er.compute_ms << " ms\n";
                return 0;
            }
            uint64_t eff_seed = resolve_seed(seed);
            auto pool = generate_prebiotic_pool(N, L, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, eff_seed);
            DualRunTelemetry tel;
            auto r = be.run_autocatalytic_sim(pool, p, stp, 0.05f, eff_seed, &tel);
            if (!j.empty()) write_autocat_json(j, r);
            std::cout << "Kauffman-RAF [" << r.backend_name << "] | N=" << N << " p=" << p
                      << " | max_RAF=" << r.max_raf_size << " | CAF=" << r.max_caf_size << " | irrRAF=" << r.irr_raf_size
                      << " | amp=" << std::fixed << std::setprecision(2) << r.autocatalytic_amplification << "x | time=" << r.compute_ms << " ms\n";
            return 0;
        }
        if (cmd == "homology") {
            std::string fasta = get_arg(argc, argv, "--fasta", "");
            uint32_t k        = get_u32(argc, argv, "--k", 3);
            float tau         = static_cast<float>(get_f64(argc, argv, "--tau", 0.55));
            uint32_t top_k    = get_u32(argc, argv, "--top", 10);
            auto mode         = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed     = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 20261219ULL);

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                auto er = be.run_evo_search(ExperimentTarget::Homology, 15, seed);
                std::cout << "Kmer-Homology EvoSearch [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | init=" << er.initial_score << " -> best=" << er.best_score
                          << " | " << er.best_summary << " | " << std::fixed << std::setprecision(1) << er.compute_ms << " ms\n";
                return 0;
            }
            auto seqs = fasta.empty()
                ? generate_prebiotic_pool(get_u32(argc, argv, "--count", 512), get_u32(argc, argv, "--len", 64),
                                          PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, resolve_seed(seed))
                : load_fasta_file(fasta);

            DualRunTelemetry tel;
            auto r = be.run_homology_search(seqs, k, tau, top_k, &tel);
            std::cout << "Kmer-Homology [" << r.backend_name << "] | N=" << r.num_sequences
                      << " | k=" << k << " | pairs_above_tau=" << r.pairs_above_threshold
                      << " | motifs(HH/tRNA/Pu)=" << r.motif_hits_hammerhead << "/"
                      << r.motif_hits_trna_tloop << "/" << r.motif_hits_polypurine
                      << " | time=" << std::fixed << std::setprecision(2) << r.compute_ms << " ms\n";
            for (size_t i = 0; i < std::min<size_t>(r.top_hits.size(), 5); ++i) {
                const auto& h = r.top_hits[i];
                std::cout << "  #" << (i + 1) << " " << h.id_a << " <-> " << h.id_b
                          << " | cos=" << std::setprecision(4) << h.kmer_cosine
                          << " | SW=" << h.sw_score << " (id=" << std::setprecision(1) << (h.sw_identity * 100.0) << "%)\n";
            }
            return 0;
        }
        if (cmd == "wetdry") {
            uint32_t pop  = get_u32(argc, argv, "--pop", 64);
            uint32_t len  = get_u32(argc, argv, "--len", 36);
            uint32_t cyc  = get_u32(argc, argv, "--cycles", 32);
            double hyd    = get_f64(argc, argv, "--hydrolysis", 0.14);
            double lig    = get_f64(argc, argv, "--ligation", 0.16);
            double mu     = get_f64(argc, argv, "--mutation", 0.012);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 2026ULL);
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                auto er = be.run_evo_search(ExperimentTarget::WetDry, 12, seed);
                if (!j.empty()) write_evo_search_json(j, er);
                std::cout << "WetDry EvoSearch [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | " << er.best_summary << " | " << std::fixed << std::setprecision(1) << er.compute_ms << " ms\n";
                return 0;
            }
            uint64_t eff_seed = resolve_seed(seed);
            auto init = generate_prebiotic_pool(pop, len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, eff_seed);
            DualRunTelemetry tel;
            auto r = be.run_wet_dry_evolution(init, cyc, hyd, lig, mu, 308.15, 353.15, eff_seed, &tel);
            if (!j.empty()) write_wetdry_json(j, r);
            std::cout << "WetDry-Sim [" << r.backend_name << "] | seed=" << eff_seed << " | pop=" << pop << " | cycles=" << cyc
                      << " | best_MFE=" << std::fixed << std::setprecision(2) << r.best_mfe_kcal
                      << " kcal/mol | time=" << r.compute_ms << " ms\n";
            if (!r.best_sequence.empty()) {
                std::cout << "  Best SEQ: " << r.best_sequence << "\n"
                          << "  Best STR: " << r.best_dot_bracket << "\n";
            }
            return 0;
        }
        if (cmd == "neutral-net") {
            std::string s = get_arg(argc, argv, "--seq", "");
            uint32_t len  = get_u32(argc, argv, "--len", 40);
            uint32_t nb   = get_u32(argc, argv, "--neighbors", 120);
            double temp_k = get_f64(argc, argv, "--temp", TEMP_AMBIENT_K);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 1994ULL);
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            if (has_flag(argc, argv, "--evolve-search")) {
                auto er = be.run_evo_search(ExperimentTarget::NeutralNet, 10, seed, temp_k);
                if (!j.empty()) write_evo_search_json(j, er);
                std::cout << "Neutral-Net Adaptive Walk [" << er.backend_name << "] | seed=" << er.seed_used
                          << " | init_rho=" << std::fixed << std::setprecision(3) << er.initial_score
                          << " -> best_rho=" << er.best_score << " | " << er.best_summary
                          << " | " << std::setprecision(1) << er.compute_ms << " ms\n";
                return 0;
            }
            uint64_t eff_seed = resolve_seed(seed);
            SequenceRecord focal = s.empty()
                ? generate_prebiotic_pool(1, len, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, eff_seed)[0]
                : make_sequence_from_str("custom_focal", s, PolymerKind::RNA);
            DualRunTelemetry tel;
            auto r = be.run_neutral_network(focal, temp_k, nb, eff_seed, &tel);
            if (!j.empty()) write_neutral_net_json(j, r);
            std::cout << "Neutral-Net [" << r.backend_name << "] | N=" << r.neighbors_evaluated
                      << " | MFE=" << std::fixed << std::setprecision(2) << r.focal_mfe_kcal
                      << " | p_MFE=" << std::setprecision(3) << r.focal_mfe_prob
                      << " | rho=" << r.mutational_robustness
                      << " | eps=" << r.structural_evolvability
                      << " | unique=" << r.unique_structures
                      << " | time=" << std::setprecision(1) << r.compute_ms << " ms\n";
            return 0;
        }
        if (cmd == "coop-race") {
            uint32_t nc   = get_u32(argc, argv, "--coop", 16);
            uint32_t ns   = get_u32(argc, argv, "--selfish", 16);
            uint32_t stp  = get_u32(argc, argv, "--steps", 120);
            double noise  = get_f64(argc, argv, "--noise", 0.0);
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 2012ULL);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            DualRunTelemetry tel;
            auto r = be.run_coop_vs_selfish(nc, ns, stp, 0.08f, &tel, resolve_seed(seed), noise);
            if (!j.empty()) write_coop_race_json(j, r);
            std::cout << "Coop-Race [" << r.backend_name << "] | coop=" << std::fixed << std::setprecision(2)
                      << r.final_coop_biomass << " vs selfish=" << r.final_selfish_biomass
                      << " | advantage=" << r.coop_advantage_ratio << "x | time=" << r.compute_ms << " ms\n";
            return 0;
        }
        if (cmd == "evo-search") {
            auto target   = parse_target(get_arg(argc, argv, "--target", "fold"));
            uint32_t gens = get_u32(argc, argv, "--gens", 24);
            double temp_k = get_f64(argc, argv, "--temp", TEMP_AMBIENT_K);
            uint64_t seed = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 0ULL);
            auto mode     = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            std::string j = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            DualRunTelemetry tel;
            auto r = be.run_evo_search(target, gens, seed, temp_k, PolymerKind::RNA, &tel);
            if (!j.empty()) write_evo_search_json(j, r);
            std::cout << "EvoSearch(" << r.experiment << ") [" << r.backend_name << "] | seed=" << r.seed_used
                      << " | " << r.metric_label << ": " << std::fixed << std::setprecision(3)
                      << r.initial_score << " -> " << r.best_score << " (delta=" << r.improvement_delta << ")"
                      << " | " << r.best_summary << " | " << std::setprecision(1) << r.compute_ms << " ms\n";
            return 0;
        }
        if (cmd == "monte-carlo") {
            auto target     = parse_target(get_arg(argc, argv, "--target", "fold"));
            uint32_t trials = get_u32(argc, argv, "--trials", 24);
            double temp_k   = get_f64(argc, argv, "--temp", TEMP_AMBIENT_K);
            uint64_t seed   = has_flag(argc, argv, "--randomize") ? 0ULL : get_u64(argc, argv, "--seed", 0ULL);
            auto mode       = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            std::string j   = get_arg(argc, argv, "--json", "");

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            DualRunTelemetry tel;
            auto r = be.run_monte_carlo(target, trials, seed, temp_k, &tel);
            if (!j.empty()) write_monte_carlo_json(j, r);
            std::cout << "Monte-Carlo(" << r.experiment << ") [" << r.backend_name << "] | trials=" << r.trials
                      << " | seed=" << r.base_seed << "\n"
                      << "  " << r.metric_name << ": mean=" << std::fixed << std::setprecision(3) << r.mean
                      << " +/- " << (r.ci95_high - r.mean) << " (95% CI [" << r.ci95_low << ", " << r.ci95_high << "])\n"
                      << "  Quantiles: min=" << r.min_val << " | P5=" << r.p05 << " | median=" << r.median
                      << " | P95=" << r.p95 << " | max=" << r.max_val << "\n"
                      << "  " << r.phase_criterion << " = " << std::setprecision(1) << (r.phase_transition_prob * 100.0)
                      << "% | time=" << r.compute_ms << " ms (split=" << tel.items_card0 << "/" << tel.items_card1 << ")\n";
            return 0;
        }
        if (cmd == "dna-saturation") {
            uint32_t len   = get_u32(argc, argv, "--len", 64);
            uint32_t iters = get_u32(argc, argv, "--iters", 6);
            bool quick     = has_flag(argc, argv, "--quick");
            auto mode      = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            std::string fa = get_arg(argc, argv, "--fasta", "");
            std::string j  = get_arg(argc, argv, "--json", "");

            std::vector<SequenceRecord> custom_pool;
            std::string src_label = "synthetic";
            if (!fa.empty()) {
                custom_pool = load_fasta_file(fa);
                size_t p = fa.find_last_of("/\\");
                src_label = "fasta:" + ((p == std::string::npos) ? fa : fa.substr(p + 1));
            }

            TTAbioBackend be;
            init_backend_for_mode(be, mode, kdir);
            auto r = be.run_dna_saturation(len, iters, quick, custom_pool.empty() ? nullptr : &custom_pool, src_label);
            if (!j.empty()) write_dna_saturation_json(j, r);
            std::cout << "DNA-Saturation [" << r.backend_name << "] | L=" << r.dna_length
                      << " nt | peak=" << std::fixed << std::setprecision(2) << r.peak_mpairs_per_sec
                      << " Mpairs/s (" << r.peak_gbp_pairs_per_sec << " Gbp-pairs/s, "
                      << std::setprecision(3) << r.peak_tflops << " TFLOPS)"
                      << " | fold=" << std::setprecision(2) << r.peak_dna_fold_kseq_s << " kSeq/s"
                      << " | dual_eff=" << std::setprecision(1) << (r.dual_scaling_efficiency * 100.0) << "%"
                      << " | power=" << r.combined_power_w << "W (" << std::setprecision(2) << r.mpairs_per_watt << " Mp/s/W)"
                      << " | AER=" << r.aer_errors << " | time=" << std::setprecision(1) << r.total_ms << " ms\n";
            for (const auto& d : r.devices) {
                std::cout << "  " << std::left << std::setw(14) << d.device_label
                          << " | " << std::setw(6) << (std::to_string(d.cores) + "c")
                          << " | " << std::fixed << std::setprecision(2) << d.peak_mpairs_s << " Mpairs/s"
                          << " | " << d.peak_gbp_s << " Gbp/s"
                          << " | " << std::setprecision(1) << d.peak_gflops << " GFLOPS"
                          << " | " << d.power_w << "W " << d.temp_c << "C " << d.aiclk_mhz << "MHz"
                          << " | " << std::setprecision(2) << d.speedup_vs_cpu << "x CPU\n";
            }
            return 0;
        }
        if (cmd == "bench-kernels") {
            uint32_t rows = get_u32(argc, argv, "--rows", 512);
            uint32_t cols = get_u32(argc, argv, "--cols", 512);
            std::string j = get_arg(argc, argv, "--json", "");
            TTAbioBackend be;
            if (!be.init(0, true, kdir)) {
                std::cerr << "Error: Tenstorrent hardware not initialized (use tt-abiogenesis-tt binary).\n";
                return 1;
            }
            auto kb = be.benchmark_custom_kernels(rows, cols);
            if (!j.empty()) write_kernels_json(j, kb);
            for (const auto& r : kb) {
                std::cout << std::left << std::setw(18) << r.kernel_name
                          << " | " << std::setw(22) << r.card_name
                          << " | unfused=" << std::fixed << std::setprecision(1) << r.unfused_us << " us"
                          << " | fused=" << r.fused_us << " us"
                          << " | speedup=" << std::setprecision(2) << r.speedup << "x"
                          << " | PCC=" << std::setprecision(6) << r.pcc << "\n";
            }
            return 0;
        }
        if (cmd == "bench-suite") {
            std::string out_dir = get_arg(argc, argv, "--out-dir", "data");
            return run_bench_suite(out_dir, kdir);
        }
        if (cmd == "audit") {
            auto mode = parse_mode(get_arg(argc, argv, "--mode", "dual"));
            return run_audit(mode, kdir);
        }

        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << "\n";
        return 2;
    }
}
