#pragma once
// ============================================================================
// tt-abiogenesis — Tenstorrent Grayskull Dual-ASIC Hardware Backend
//   - Heterogeneous Dual-Card 196-Core Parallelism:
//       Card 0: Grayskull e150 (108 Tensix cores, PCIe Gen4x16) -> 58% load
//       Card 1: Grayskull e75  ( 88 Tensix cores, PCIe Gen3x4 ) -> 42% load
//   - 4 Custom Bare-Metal RISC-V Tensix Fused L1 SRAM Kernels:
//       1. bp_boltzmann      : P_ij = exp(C_ij * beta) * M_hairpin(i, j)
//       2. quasispecies_step : X_next = ReLU(QX * inv_mean_f - decay * X_prev)
//       3. autocat_rk_step   : C_next = ReLU(C*(1-dt*d) + dt*(Phi + J*C))
//       4. homology_filter   : H_ij = (ReLU(S_ij - tau))^2
//   - Cached RISC-V Programs + HiFi4 BF16 Matmul + Process-wide flock() UMD Lock
//   - Lock-Free Sysfs Telemetry (Temp, Power, AICLK, Voltage, Current, PCIe AER)
// ============================================================================

#include "abio_types.hpp"
#include "abio_engines.hpp"
#include "seq_codec.hpp"
#include "tt_telemetry.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifdef TT_METAL_ENABLED
#include <bit>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include "ttnn/device.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/work_split.hpp>
#endif

namespace abio {

enum class CardSelectMode : int {
    CpuOnly   = 0,
    Card0Only = 1,
    Card1Only = 2,
    DualBoth  = 3,
};

struct KernelBenchResult {
    std::string kernel_name;
    std::string card_name;
    uint32_t    rows = 0;
    uint32_t    cols = 0;
    uint32_t    cores_used = 0;
    uint32_t    total_cores = 0;
    double      unfused_us = 0.0;
    double      fused_us = 0.0;
    double      speedup = 0.0;
    double      pcc = 0.0;
    double      rmse = 0.0;
    double      max_abs_err = 0.0;
};

struct DualRunTelemetry {
    std::string mode_name = "cpu_fp32";
    double      total_ms = 0.0;
    double      silicon_ms = 0.0;
    double      compute_only_ms = 0.0;
    uint32_t    items_card0 = 0;
    uint32_t    items_card1 = 0;
    TTCardTelemetry card0_start, card0_end;
    TTCardTelemetry card1_start, card1_end;
};

// Host helper: transpose dense FP32 matrix A[R x C] -> A_T[C x R]
inline std::vector<float> transpose_f32(const std::vector<float>& A, uint32_t R, uint32_t C) {
    std::vector<float> AT(static_cast<size_t>(C) * R, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        const float* src = &A[static_cast<size_t>(r) * C];
        for (uint32_t c = 0; c < C; ++c) {
            AT[static_cast<size_t>(c) * R + r] = src[c];
        }
    }
    return AT;
}

#ifndef TT_METAL_ENABLED

class TTAbioBackend {
public:
    static bool compiled_with_tt_metal() { return false; }
    bool is_ready() const { return false; }
    bool is_dual_card() const { return false; }
    CardSelectMode active_mode() const { return CardSelectMode::CpuOnly; }
    int available_card_mask() const { return 0; }
    bool set_active_mode(CardSelectMode m) { return m == CardSelectMode::CpuOnly; }
    std::string describe() const {
        return "CPU-only build (compile with 'make tt' for Dual Tenstorrent Grayskull)";
    }
    bool init(int = 0, bool = true, const std::string& = "kernels") { return false; }
    void shutdown() {}

    std::vector<FoldingResult> fold_batch(
        const std::vector<SequenceRecord>& seqs,
        double temperature_k = TEMP_AMBIENT_K,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<FoldingResult> out;
        out.reserve(seqs.size());
        for (const auto& s : seqs) out.push_back(fold_sequence_cpu(s, temperature_k));
        if (tel) {
            tel->mode_name = "cpu_fp32";
            tel->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return out;
    }

    QuasispeciesSweepResult run_quasispecies_sweep(
        const std::vector<SequenceRecord>& cloud,
        double master_superiority = 10.0,
        uint32_t generations = 80,
        const std::vector<double>& mu_grid = {},
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_quasispecies_sweep_cpu(cloud, master_superiority, generations, mu_grid);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    AutocatalyticResult run_autocatalytic_sim(
        const std::vector<SequenceRecord>& pool,
        double catalysis_density = 0.08,
        uint32_t steps = 120,
        float dt = 0.05f,
        uint64_t seed = 1986,
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_autocatalytic_sim_cpu(pool, catalysis_density, steps, dt, seed);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    HomologySearchResult run_homology_search(
        const std::vector<SequenceRecord>& seqs,
        uint32_t k = 3,
        float tau = 0.55f,
        uint32_t top_k = 15,
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_homology_search_cpu(seqs, k, tau, top_k);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    std::vector<AutocatalyticResult> run_autocatalytic_sweep(
        const std::vector<SequenceRecord>& pool,
        const std::vector<double>& densities,
        uint32_t steps = 100,
        float dt = 0.05f,
        uint64_t seed = 1986,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<AutocatalyticResult> out;
        out.reserve(densities.size());
        for (double p : densities) out.push_back(run_autocatalytic_sim_cpu(pool, p, steps, dt, seed));
        if (tel) {
            tel->mode_name = "cpu_fp32";
            tel->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return out;
    }

    WetDryEvolutionResult run_wet_dry_evolution(
        std::vector<SequenceRecord> pop,
        uint32_t cycles = 40,
        double hydrolysis_rate = 0.14,
        double ligation_rate = 0.12,
        double mutation_rate = 0.015,
        double wet_temp_k = 308.15,
        double dry_temp_k = 353.15,
        uint64_t seed = 2026,
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_wet_dry_evolution_cpu(std::move(pop), cycles, hydrolysis_rate, ligation_rate,
                                           mutation_rate, wet_temp_k, dry_temp_k, seed);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    CoopVsSelfishResult run_coop_vs_selfish(
        uint32_t n_coop = 16,
        uint32_t n_self = 16,
        uint32_t steps = 120,
        float dt = 0.08f,
        DualRunTelemetry* tel = nullptr,
        uint64_t seed = 0,
        double noise_sigma = 0.0)
    {
        auto r = run_coop_vs_selfish_cpu(n_coop, n_self, steps, dt, seed, noise_sigma);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    NeutralNetworkResult run_neutral_network(
        const SequenceRecord& focal,
        double temperature_k = TEMP_AMBIENT_K,
        uint32_t max_neighbors = 128,
        uint64_t seed = 1994,
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_neutral_network_cpu(focal, temperature_k, max_neighbors, seed);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    EvoSearchResult run_evo_search(
        ExperimentTarget target,
        uint32_t generations = 24,
        uint64_t seed = 0,
        double temp_k = TEMP_AMBIENT_K,
        PolymerKind kind = PolymerKind::RNA,
        DualRunTelemetry* tel = nullptr)
    {
        EvoSearchResult r;
        switch (target) {
            case ExperimentTarget::Fold:         r = run_evo_search_fold_cpu(44, temp_k, kind, generations, seed); break;
            case ExperimentTarget::Quasispecies: r = run_evo_search_quasispecies_cpu(64, 40, std::min(generations, 20u), seed); break;
            case ExperimentTarget::Raf:          r = run_evo_search_raf_cpu(64, 36, 0.06, std::min(generations, 24u), seed); break;
            case ExperimentTarget::CoopRace:     r = run_evo_search_raf_cpu(64, 36, 0.08, std::min(generations, 24u), seed); break;
            case ExperimentTarget::Homology:     r = run_evo_search_homology_cpu(96, 48, std::min(generations, 20u), seed); break;
            case ExperimentTarget::WetDry:       r = run_evo_search_wetdry_cpu(32, 32, 12, std::min(generations, 14u), seed); break;
            case ExperimentTarget::NeutralNet:   r = run_evo_search_neutral_walk_cpu(36, temp_k, std::min(generations, 14u), seed); break;
        }
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    MonteCarloReport run_monte_carlo(
        ExperimentTarget target,
        uint32_t trials = 24,
        uint64_t seed = 0,
        double temp_k = TEMP_AMBIENT_K,
        DualRunTelemetry* tel = nullptr)
    {
        auto r = run_monte_carlo_cpu(target, trials, seed, temp_k);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    std::vector<KernelBenchResult> benchmark_custom_kernels(uint32_t = 512, uint32_t = 512) { return {}; }
};

#else // TT_METAL_ENABLED

class TTAbioBackend {
    using Tensor  = tt::tt_metal::Tensor;
    using IDevice = tt::tt_metal::IDevice;
    using Program = tt::tt_metal::Program;
    using Clock   = std::chrono::steady_clock;

    struct CachedProg {
        Program prog;
        tt::tt_metal::KernelHandle r_id{};
        tt::tt_metal::KernelHandle c_id{};
        tt::tt_metal::KernelHandle w_id{};
        uint32_t num_cores = 0;
        std::vector<tt::tt_metal::CoreCoord> cores;
        std::vector<uint32_t> offsets;
        std::vector<uint32_t> counts;
    };

    struct CardContext {
        IDevice* dev = nullptr;
        int      dev_id = -1;
        uint32_t total_cores = 0;
        std::optional<Tensor> d_wbp_rna; // 32x32 Watson-Crick + GU wobble tile
        std::optional<Tensor> d_wbp_dna; // 32x32 Watson-Crick DNA tile
        std::unordered_map<uint64_t, Tensor> mask_cache; // persistent (L, L_pad) hairpin masks
        std::unordered_map<uint64_t, std::unique_ptr<CachedProg>> prog_cache;

        void release() {
            prog_cache.clear();
            for (auto& [k, t] : mask_cache) { try { t.deallocate(true); } catch (...) {} }
            mask_cache.clear();
            auto drop = [](std::optional<Tensor>& t) {
                if (t.has_value()) { try { t->deallocate(true); } catch (...) {} t.reset(); }
            };
            drop(d_wbp_rna);
            drop(d_wbp_dna);
        }
    };

    int lock_fd_ = -1;
    std::map<chip_id_t, IDevice*> dev_map_;
    CardContext card0_;
    CardContext card1_;
    bool dual_card_ = false;
    bool ready_     = false;
    CardSelectMode active_mode_ = CardSelectMode::CpuOnly;

    std::string k_bp_r_,  k_bp_c_,  k_bp_w_;
    std::string k_qs_r_,  k_qs_c_,  k_qs_w_;
    std::string k_ac_r_,  k_ac_c_,  k_ac_w_;
    std::string k_hm_r_,  k_hm_c_,  k_hm_w_;

    static double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    static double us_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }

    static ttnn::GrayskullComputeKernelConfig compute_cfg(MathFidelity fid = MathFidelity::HiFi4) {
        return ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = fid,
            .math_approx_mode = false,
        };
    }

    static Tensor upload_tile_f32(IDevice* dev, const std::vector<float>& vals, uint32_t rows, uint32_t cols,
                                  tt::tt_metal::DataType dt = tt::tt_metal::DataType::BFLOAT16) {
        using namespace tt::tt_metal;
        Tensor host_t = Tensor::from_vector(
            vals, TensorSpec(ttnn::SimpleShape({1, 1, rows, cols}),
                             TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
        return host_t.to(dev, ttnn::DRAM_MEMORY_CONFIG);
    }

    static Tensor alloc_zeros_tile(IDevice* dev, uint32_t rows, uint32_t cols) {
        std::vector<float> z(static_cast<size_t>(rows) * cols, 0.0f);
        return upload_tile_f32(dev, z, rows, cols);
    }

    static std::vector<float> read_tile_f32(const Tensor& t, uint32_t rows, uint32_t cols) {
        auto v = t.cpu(true).to_vector<float>();
        size_t need = static_cast<size_t>(rows) * cols;
        if (v.size() > need) v.resize(need);
        return v;
    }

    static Tensor matmul_bf16(const Tensor& a, const Tensor& b) {
        return ttnn::matmul(
            a, b, false, false,
            ttnn::DRAM_MEMORY_CONFIG,
            tt::tt_metal::DataType::BFLOAT16,
            std::nullopt, std::nullopt,
            compute_cfg(MathFidelity::HiFi4));
    }

    void acquire_umd_lock() {
        lock_fd_ = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDONLY);
        if (lock_fd_ < 0) {
            lock_fd_ = ::open("/tmp/grayskull_tt_metal_umd.lock", O_CREAT | O_RDONLY, 0666);
        }
        if (lock_fd_ < 0) throw std::runtime_error("Failed to open /tmp/grayskull_tt_metal_umd.lock");
        if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(lock_fd_);
            lock_fd_ = -1;
            throw std::runtime_error("Another tt-metal process holds /dev/tenstorrent/* lock!");
        }
    }

    void release_umd_lock() {
        if (lock_fd_ >= 0) { ::flock(lock_fd_, LOCK_UN); ::close(lock_fd_); lock_fd_ = -1; }
    }

    static uint64_t prog_key(uint8_t kind_id, uint32_t num_tiles) {
        return (static_cast<uint64_t>(kind_id) << 40) | static_cast<uint64_t>(num_tiles);
    }

    CachedProg& get_or_build_prog(
        CardContext& ctx, uint8_t kind_id,
        const std::string& reader, const std::string& compute, const std::string& writer,
        uint32_t rows, uint32_t cols, uint32_t num_cbs)
    {
        using namespace tt::tt_metal;
        const uint32_t num_tiles = (rows / TILE_SZ) * (cols / TILE_SZ);
        const uint64_t key = prog_key(kind_id, num_tiles);
        auto it = ctx.prog_cache.find(key);
        if (it != ctx.prog_cache.end()) return *it->second;

        auto cp = std::make_unique<CachedProg>();
        cp->prog = CreateProgram();
        auto grid = ctx.dev->compute_with_storage_grid_size();
        auto [nc, all_cores, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, num_tiles);
        cp->num_cores = nc;

        const uint32_t tile_bytes = 2048; // 32x32 BF16 = 2048 bytes
        for (uint32_t i = 0; i < num_cbs; ++i) {
            auto idx = static_cast<tt::CBIndex>(i);
            CircularBufferConfig cb = CircularBufferConfig(2 * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(cp->prog, all_cores, cb);
        }

        cp->r_id = CreateKernel(cp->prog, reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        cp->w_id = CreateKernel(cp->prog, writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        cp->c_id = CreateKernel(cp->prog, compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        cp->cores.reserve(nc);
        cp->offsets.reserve(nc);
        cp->counts.reserve(nc);
        uint32_t toff = 0;
        for (uint32_t idx = 0; idx < nc; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            cp->cores.push_back(c);
            cp->offsets.push_back(toff);
            cp->counts.push_back(nt);
            toff += nt;
        }

        CachedProg& ref = *cp;
        ctx.prog_cache.emplace(key, std::move(cp));
        return ref;
    }

    // Kernel #1 launcher: P_out = exp(C * beta) * M
    void enqueue_bp_boltzmann(CardContext& ctx, const Tensor& C, const Tensor& M,
                              const Tensor& out, uint32_t rows, uint32_t cols, float beta) {
        using namespace tt::tt_metal;
        CachedProg& cp = get_or_build_prog(ctx, 1, k_bp_r_, k_bp_c_, k_bp_w_, rows, cols, 4);
        uint32_t ca = C.buffer()->address(), ma = M.buffer()->address(), oa = out.buffer()->address();
        uint32_t bb = std::bit_cast<uint32_t>(beta);
        for (uint32_t i = 0; i < cp.num_cores; ++i) {
            SetRuntimeArgs(cp.prog, cp.r_id, cp.cores[i], {ca, ma, cp.offsets[i], cp.counts[i]});
            SetRuntimeArgs(cp.prog, cp.c_id, cp.cores[i], {cp.counts[i], bb});
            SetRuntimeArgs(cp.prog, cp.w_id, cp.cores[i], {oa, cp.offsets[i], cp.counts[i]});
        }
        EnqueueProgram(ctx.dev->command_queue(), cp.prog, false);
    }

    // Kernel #2 launcher: X_next = ReLU(QX * inv_mean_f - decay * X_prev)
    void enqueue_quasispecies_step(CardContext& ctx, const Tensor& QX, const Tensor& X_prev,
                                   const Tensor& out, uint32_t rows, uint32_t cols,
                                   float inv_mean_f, float decay) {
        using namespace tt::tt_metal;
        CachedProg& cp = get_or_build_prog(ctx, 2, k_qs_r_, k_qs_c_, k_qs_w_, rows, cols, 6);
        uint32_t qa = QX.buffer()->address(), xa = X_prev.buffer()->address(), oa = out.buffer()->address();
        uint32_t ib = std::bit_cast<uint32_t>(inv_mean_f);
        uint32_t db = std::bit_cast<uint32_t>(decay);
        for (uint32_t i = 0; i < cp.num_cores; ++i) {
            SetRuntimeArgs(cp.prog, cp.r_id, cp.cores[i], {qa, xa, cp.offsets[i], cp.counts[i]});
            SetRuntimeArgs(cp.prog, cp.c_id, cp.cores[i], {cp.counts[i], ib, db});
            SetRuntimeArgs(cp.prog, cp.w_id, cp.cores[i], {oa, cp.offsets[i], cp.counts[i]});
        }
        EnqueueProgram(ctx.dev->command_queue(), cp.prog, false);
    }

    // Kernel #3 launcher: C_next = ReLU(C + dt*(Phi + (J - eff_decay)*C))
    void enqueue_autocat_step(CardContext& ctx, const Tensor& C, const Tensor& J, const Tensor& Phi,
                              const Tensor& out, uint32_t rows, uint32_t cols,
                              float dt, float eff_decay) {
        using namespace tt::tt_metal;
        CachedProg& cp = get_or_build_prog(ctx, 3, k_ac_r_, k_ac_c_, k_ac_w_, rows, cols, 8);
        uint32_t ca = C.buffer()->address(), ja = J.buffer()->address(), pa = Phi.buffer()->address();
        uint32_t oa = out.buffer()->address();
        uint32_t dt_b    = std::bit_cast<uint32_t>(dt);
        uint32_t decay_b = std::bit_cast<uint32_t>(eff_decay);
        for (uint32_t i = 0; i < cp.num_cores; ++i) {
            SetRuntimeArgs(cp.prog, cp.r_id, cp.cores[i], {ca, ja, pa, cp.offsets[i], cp.counts[i]});
            SetRuntimeArgs(cp.prog, cp.c_id, cp.cores[i], {cp.counts[i], dt_b, decay_b});
            SetRuntimeArgs(cp.prog, cp.w_id, cp.cores[i], {oa, cp.offsets[i], cp.counts[i]});
        }
        EnqueueProgram(ctx.dev->command_queue(), cp.prog, false);
    }

    // Kernel #4 launcher: H_out = (ReLU(S - tau))^2
    void enqueue_homology_filter(CardContext& ctx, const Tensor& S, const Tensor& out,
                                 uint32_t rows, uint32_t cols, float tau) {
        using namespace tt::tt_metal;
        CachedProg& cp = get_or_build_prog(ctx, 4, k_hm_r_, k_hm_c_, k_hm_w_, rows, cols, 3);
        uint32_t sa = S.buffer()->address(), oa = out.buffer()->address();
        uint32_t tb = std::bit_cast<uint32_t>(tau);
        for (uint32_t i = 0; i < cp.num_cores; ++i) {
            SetRuntimeArgs(cp.prog, cp.r_id, cp.cores[i], {sa, cp.offsets[i], cp.counts[i]});
            SetRuntimeArgs(cp.prog, cp.c_id, cp.cores[i], {cp.counts[i], tb});
            SetRuntimeArgs(cp.prog, cp.w_id, cp.cores[i], {oa, cp.offsets[i], cp.counts[i]});
        }
        EnqueueProgram(ctx.dev->command_queue(), cp.prog, false);
    }

    CardContext* primary_active_card() {
        if (active_mode_ == CardSelectMode::Card1Only && card1_.dev) return &card1_;
        if (card0_.dev) return &card0_;
        return card1_.dev ? &card1_ : nullptr;
    }

    bool use_dual_now() const {
        return ready_ && active_mode_ == CardSelectMode::DualBoth && dual_card_ && card0_.dev && card1_.dev;
    }

    void snapshot_tel_start(DualRunTelemetry* tel) const {
        if (!tel) return;
        if (card0_.dev_id >= 0) tel->card0_start = read_tt_card_telemetry(card0_.dev_id);
        if (card1_.dev_id >= 0) tel->card1_start = read_tt_card_telemetry(card1_.dev_id);
    }
    void snapshot_tel_end(DualRunTelemetry* tel) const {
        if (!tel) return;
        if (card0_.dev_id >= 0) tel->card0_end = read_tt_card_telemetry(card0_.dev_id);
        if (card1_.dev_id >= 0) tel->card1_end = read_tt_card_telemetry(card1_.dev_id);
    }

public:
    TTAbioBackend() = default;
    ~TTAbioBackend() { shutdown(); }

    static bool compiled_with_tt_metal() { return true; }
    bool is_ready() const { return ready_; }
    bool is_dual_card() const { return dual_card_; }
    CardSelectMode active_mode() const { return active_mode_; }

    int available_card_mask() const {
        if (!ready_) return 0;
        int m = 0;
        if (card0_.dev && card0_.dev_id >= 0) m |= (1 << card0_.dev_id);
        if (card1_.dev && card1_.dev_id >= 0) m |= (1 << card1_.dev_id);
        return m;
    }

    bool set_active_mode(CardSelectMode m) {
        if (m == CardSelectMode::CpuOnly) { active_mode_ = m; return true; }
        if (!ready_) return false;
        int mask = available_card_mask();
        if (m == CardSelectMode::Card0Only && (mask & 1)) { active_mode_ = m; return true; }
        if (m == CardSelectMode::Card1Only && (mask & 2)) { active_mode_ = m; return true; }
        if (m == CardSelectMode::DualBoth && (mask & 3) == 3) { active_mode_ = m; return true; }
        return false;
    }

    std::string describe() const {
        if (!ready_) return "Tenstorrent Grayskull backend (uninitialized)";
        if (active_mode_ == CardSelectMode::CpuOnly) return "Portable CPU FP32 [GRAYSKULL STANDBY]";
        auto fmt = [](const CardContext& cc) {
            auto g = cc.dev->compute_with_storage_grid_size();
            return "Grayskull dev" + std::to_string(cc.dev_id) + " (" +
                   std::to_string(g.x) + "x" + std::to_string(g.y) + "=" +
                   std::to_string(cc.total_cores) + "c)";
        };
        if (use_dual_now()) {
            return fmt(card0_) + " + " + fmt(card1_) + " [DUAL-CARD 196-CORE 58/42]";
        }
        if (active_mode_ == CardSelectMode::Card1Only && card1_.dev) return fmt(card1_) + " [SOLO e75]";
        return fmt(card0_) + " [SOLO e150]";
    }

    bool init(int primary_dev = 0, bool enable_dual = true, const std::string& kdir = "kernels") {
        shutdown();
        k_bp_r_ = std::filesystem::absolute(kdir + "/bp_boltzmann_reader.cpp").string();
        k_bp_c_ = std::filesystem::absolute(kdir + "/bp_boltzmann_compute.cpp").string();
        k_bp_w_ = std::filesystem::absolute(kdir + "/bp_boltzmann_writer.cpp").string();

        k_qs_r_ = std::filesystem::absolute(kdir + "/quasispecies_step_reader.cpp").string();
        k_qs_c_ = std::filesystem::absolute(kdir + "/quasispecies_step_compute.cpp").string();
        k_qs_w_ = std::filesystem::absolute(kdir + "/quasispecies_step_writer.cpp").string();

        k_ac_r_ = std::filesystem::absolute(kdir + "/autocat_rk_reader.cpp").string();
        k_ac_c_ = std::filesystem::absolute(kdir + "/autocat_rk_compute.cpp").string();
        k_ac_w_ = std::filesystem::absolute(kdir + "/autocat_rk_writer.cpp").string();

        k_hm_r_ = std::filesystem::absolute(kdir + "/homology_filter_reader.cpp").string();
        k_hm_c_ = std::filesystem::absolute(kdir + "/homology_filter_compute.cpp").string();
        k_hm_w_ = std::filesystem::absolute(kdir + "/homology_filter_writer.cpp").string();

        for (const auto& p : {k_bp_r_, k_bp_c_, k_bp_w_, k_qs_r_, k_qs_c_, k_qs_w_,
                              k_ac_r_, k_ac_c_, k_ac_w_, k_hm_r_, k_hm_c_, k_hm_w_}) {
            if (!std::filesystem::exists(p)) {
                throw std::runtime_error("Missing RISC-V Tensix kernel file: " + p);
            }
        }

        auto cards = discover_tt_cards();
        if (cards.empty()) return false;

        acquire_umd_lock();

        card0_.dev_id = primary_dev;
        bool open_both = (enable_dual && cards.size() >= 2);
        std::vector<chip_id_t> ids;
        if (open_both) {
            card1_.dev_id = (primary_dev == 0) ? 1 : 0;
            ids = {static_cast<chip_id_t>(card0_.dev_id), static_cast<chip_id_t>(card1_.dev_id)};
        } else {
            card1_.dev_id = -1;
            ids = {static_cast<chip_id_t>(card0_.dev_id)};
        }

        dev_map_ = tt::tt_metal::detail::CreateDevices(ids);
        auto setup_card = [&](CardContext& cc) {
            cc.dev = dev_map_.at(static_cast<chip_id_t>(cc.dev_id));
            cc.dev->enable_program_cache();
            auto g = cc.dev->compute_with_storage_grid_size();
            cc.total_cores = g.x * g.y;
            cc.d_wbp_rna = upload_tile_f32(cc.dev, build_basepair_affinity_tile(PolymerKind::RNA), TILE_SZ, TILE_SZ);
            cc.d_wbp_dna = upload_tile_f32(cc.dev, build_basepair_affinity_tile(PolymerKind::DNA), TILE_SZ, TILE_SZ);
            tt::tt_metal::Synchronize(cc.dev);
        };

        setup_card(card0_);
        if (open_both) {
            setup_card(card1_);
            dual_card_ = true;
        } else {
            card1_.dev = nullptr;
            dual_card_ = false;
        }

        ready_ = true;
        active_mode_ = dual_card_
            ? CardSelectMode::DualBoth
            : (card0_.dev_id == 1 ? CardSelectMode::Card1Only : CardSelectMode::Card0Only);
        return true;
    }

    // ========================================================================
    // MODULE 1 (SILICON): Dual-Card Contact-Map Matmul + Fused Boltzmann Kernel
    // ========================================================================
    std::vector<FoldingResult> fold_batch(
        const std::vector<SequenceRecord>& seqs,
        double temperature_k = TEMP_AMBIENT_K,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || seqs.empty()) {
            std::vector<FoldingResult> out;
            out.reserve(seqs.size());
            for (const auto& s : seqs) out.push_back(fold_sequence_cpu(s, temperature_k));
            if (tel) { tel->mode_name = "cpu_fp32"; tel->total_ms = ms_since(t0); }
            return out;
        }

        snapshot_tel_start(tel);
        const float beta = safe_boltzmann_beta(temperature_k);
        const uint32_t N = static_cast<uint32_t>(seqs.size());
        std::vector<FoldingResult> results(N);

        // Single-threaded non-blocking dual-CQ overlap: enqueue e75 & e150 in lockstep batches
        // (avoids multi-thread races in tt-metal v0.55.0 while achieving true 196-core overlap!)
        struct FoldFlight {
            CardContext* ctx = nullptr;
            uint32_t seq_idx = 0;
            uint32_t L_pad   = 0;
            std::optional<Tensor> d_E, d_ET, d_EW, d_C, d_P;
            void release() {
                auto drop = [](std::optional<Tensor>& t) {
                    if (t.has_value()) { try { t->deallocate(true); } catch (...) {} t.reset(); }
                };
                drop(d_E); drop(d_ET); drop(d_EW); drop(d_C); drop(d_P);
            }
        };

        // Persistent per-card hairpin mask cache + pipelined dual-CQ batching (depth=4 per card)
        auto get_mask = [&](CardContext& ctx, uint32_t L, uint32_t L_pad) -> const Tensor& {
            uint64_t mkey = (static_cast<uint64_t>(L) << 32) | L_pad;
            auto mit = ctx.mask_cache.find(mkey);
            if (mit == ctx.mask_cache.end()) {
                auto M_h = build_hairpin_mask(L, L_pad);
                mit = ctx.mask_cache.emplace(mkey, upload_tile_f32(ctx.dev, M_h, L_pad, L_pad)).first;
            }
            return mit->second;
        };

        auto enqueue_one = [&](CardContext& ctx, uint32_t idx) -> FoldFlight {
            FoldFlight fl;
            fl.ctx = &ctx;
            fl.seq_idx = idx;
            const auto& seq = seqs[idx];
            const uint32_t L = static_cast<uint32_t>(seq.bases.size());
            if (L == 0) return fl;

            auto E_h  = encode_onehot_tile_padded(seq, fl.L_pad);
            auto ET_h = transpose_f32(E_h, fl.L_pad, TILE_SZ);
            fl.d_E  = upload_tile_f32(ctx.dev, E_h,  fl.L_pad, TILE_SZ);
            fl.d_ET = upload_tile_f32(ctx.dev, ET_h, TILE_SZ, fl.L_pad);
            const Tensor& d_W = (seq.kind == PolymerKind::DNA) ? *ctx.d_wbp_dna : *ctx.d_wbp_rna;

            fl.d_EW = matmul_bf16(*fl.d_E, d_W);
            fl.d_C  = matmul_bf16(*fl.d_EW, *fl.d_ET);
            const Tensor& d_M = get_mask(ctx, L, fl.L_pad);
            fl.d_P = alloc_zeros_tile(ctx.dev, fl.L_pad, fl.L_pad);
            enqueue_bp_boltzmann(ctx, *fl.d_C, d_M, *fl.d_P, fl.L_pad, fl.L_pad, beta);
            return fl;
        };

        auto finish_wave = [&](std::vector<FoldFlight>& wave) {
            if (wave.empty()) return;
            tt::tt_metal::Finish(wave.front().ctx->dev->command_queue());
            for (auto& fl : wave) {
                const auto& seq = seqs[fl.seq_idx];
                if (!fl.d_P.has_value()) {
                    results[fl.seq_idx] = fold_sequence_cpu(seq, temperature_k);
                } else {
                    auto P_h = read_tile_f32(*fl.d_P, fl.L_pad, fl.L_pad);
                    fl.release();
                    results[fl.seq_idx] = fold_sequence_cpu(seq, temperature_k, &P_h, fl.L_pad);
                }
            }
            wave.clear();
        };

        static constexpr uint32_t WAVE_DEPTH = 4;
        auto ts0 = Clock::now();
        if (use_dual_now() && N >= 2) {
            uint32_t split = static_cast<uint32_t>(std::round(static_cast<double>(N) * 0.58));
            split = std::clamp<uint32_t>(split, 1, N - 1);
            uint32_t i0 = 0, i1 = split;
            std::vector<FoldFlight> w0, w1;
            w0.reserve(WAVE_DEPTH); w1.reserve(WAVE_DEPTH);
            while (i0 < split || i1 < N) {
                for (uint32_t k = 0; k < WAVE_DEPTH && i1 < N; ++k)     w1.push_back(enqueue_one(card1_, i1++));
                for (uint32_t k = 0; k < WAVE_DEPTH && i0 < split; ++k) w0.push_back(enqueue_one(card0_, i0++));
                finish_wave(w0);
                finish_wave(w1);
            }
            if (tel) { tel->items_card0 = split; tel->items_card1 = N - split; }
        } else {
            CardContext* cc = primary_active_card();
            std::vector<FoldFlight> w0;
            w0.reserve(WAVE_DEPTH);
            for (uint32_t i = 0; i < N; ) {
                for (uint32_t k = 0; k < WAVE_DEPTH && i < N; ++k) w0.push_back(enqueue_one(*cc, i++));
                finish_wave(w0);
            }
            if (tel) {
                if (cc == &card0_) tel->items_card0 = N;
                else tel->items_card1 = N;
            }
        }
        double sil_ms = ms_since(ts0);
        snapshot_tel_end(tel);
        if (tel) {
            tel->mode_name = describe();
            tel->silicon_ms = sil_ms;
            tel->total_ms = ms_since(t0);
        }
        return results;
    }

    // ========================================================================
    // MODULE 2 (SILICON): Dual-Card Eigen Quasispecies & Error Catastrophe
    // ========================================================================
    QuasispeciesSweepResult run_quasispecies_sweep(
        const std::vector<SequenceRecord>& cloud,
        double master_superiority = 10.0,
        uint32_t generations = 80,
        const std::vector<double>& mu_grid = {},
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || cloud.empty()) {
            auto r = run_quasispecies_sweep_cpu(cloud, master_superiority, generations, mu_grid);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        snapshot_tel_start(tel);
        QuasispeciesSweepResult res;
        res.backend_name = describe();

        const uint32_t N = static_cast<uint32_t>(cloud.size());
        const uint32_t L = static_cast<uint32_t>(cloud[0].bases.size());
        res.num_genotypes = N;
        res.seq_length = L;
        res.master_superiority_sigma = master_superiority;
        res.theoretical_error_threshold = (L > 0 && master_superiority > 1.0)
            ? (std::log(master_superiority) / static_cast<double>(L)) : 0.0;

        // Step 1: Compute pairwise Hamming distance matrix on Card 0 via HiFi4 Matmul: Matches = S * S^T
        uint32_t N_pad = 0, D_pad = 0;
        auto S_h  = encode_batch_onehot_flat(cloud, L, N_pad, D_pad);
        auto ST_h = transpose_f32(S_h, N_pad, D_pad);

        CardContext* primary = primary_active_card();
        Tensor d_S  = upload_tile_f32(primary->dev, S_h,  N_pad, D_pad);
        Tensor d_ST = upload_tile_f32(primary->dev, ST_h, D_pad, N_pad);
        Tensor d_M  = matmul_bf16(d_S, d_ST);
        tt::tt_metal::Finish(primary->dev->command_queue());
        auto matches = read_tile_f32(d_M, N_pad, N_pad);
        d_S.deallocate(true); d_ST.deallocate(true); d_M.deallocate(true);

        std::vector<float> hamming(static_cast<size_t>(N_pad) * N_pad, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                if (i == j) {
                    hamming[static_cast<size_t>(i) * N_pad + j] = 0.0f;
                } else {
                    hamming[static_cast<size_t>(i) * N_pad + j] =
                        std::max(0.0f, static_cast<float>(L) - matches[static_cast<size_t>(i) * N_pad + j]);
                }
            }
        }

        std::vector<float> fitness(N, 1.0f);
        fitness[0] = static_cast<float>(master_superiority);
        for (uint32_t i = 1; i < N; ++i) {
            double gc = cloud[i].gc_content();
            fitness[i] = static_cast<float>(1.0 + 0.08 * (1.0 - std::abs(gc - 0.55)));
        }

        std::vector<double> mus = mu_grid;
        if (mus.empty()) {
            double mu_max = std::min(0.35, std::max(0.08, 3.0 * res.theoretical_error_threshold));
            for (int k = 0; k <= 16; ++k) mus.push_back(mu_max * static_cast<double>(k) / 16.0);
        }

        const uint32_t M_pts = static_cast<uint32_t>(mus.size());
        res.curve.resize(M_pts);

        // Build initial tiled state [N_pad x 32]: col 0 = canonical 50/50 start, cols 1..31 = ensemble replicas
        std::vector<float> X0_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        for (uint32_t c = 0; c < TILE_SZ; ++c) {
            float m0 = (c == 0) ? 0.5f : (0.30f + 0.40f * static_cast<float>(c) / 31.0f);
            X0_h[0 * TILE_SZ + c] = (N == 1) ? 1.0f : m0;
            if (N > 1) {
                float rem = (1.0f - m0) / static_cast<float>(N - 1);
                for (uint32_t i = 1; i < N; ++i) X0_h[static_cast<size_t>(i) * TILE_SZ + c] = rem;
            }
        }

        // Lockstep single-host-thread dual-CQ execution for Quasispecies mutation-rate sweep
        struct MuState {
            CardContext* ctx = nullptr;
            uint32_t mi = 0;
            double mu = 0.0;
            double mean_f = 1.0;
            std::optional<Tensor> d_Qf, d_X, d_Xn, d_QX;
            void release() {
                auto drop = [](std::optional<Tensor>& t) {
                    if (t.has_value()) { try { t->deallocate(true); } catch (...) {} t.reset(); }
                };
                drop(d_Qf); drop(d_X); drop(d_Xn); drop(d_QX);
            }
        };

        auto init_mu = [&](CardContext& ctx, uint32_t mi) -> MuState {
            MuState st;
            st.ctx = &ctx;
            st.mi  = mi;
            st.mu  = mus[mi];
            auto Q = build_quasispecies_transition_matrix(hamming, N, N_pad, L, st.mu);
            std::vector<float> Qf(static_cast<size_t>(N_pad) * N_pad, 0.0f);
            for (uint32_t i = 0; i < N; ++i) {
                for (uint32_t j = 0; j < N; ++j) {
                    Qf[static_cast<size_t>(i) * N_pad + j] = Q[static_cast<size_t>(i) * N_pad + j] * fitness[j];
                }
            }
            st.d_Qf = upload_tile_f32(ctx.dev, Qf, N_pad, N_pad);
            st.d_X  = upload_tile_f32(ctx.dev, X0_h, N_pad, TILE_SZ);
            st.d_Xn = alloc_zeros_tile(ctx.dev, N_pad, TILE_SZ);
            return st;
        };

        auto finalize_mu = [&](MuState& st) {
            auto final_h = read_tile_f32(*st.d_X, N_pad, TILE_SZ);
            st.release();
            std::vector<float> x_col0(N, 0.0f);
            double sum_x = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                x_col0[i] = std::max(0.0f, final_h[static_cast<size_t>(i) * TILE_SZ]);
                sum_x += x_col0[i];
            }
            if (sum_x > 1e-12) {
                for (uint32_t i = 0; i < N; ++i) x_col0[i] = static_cast<float>(x_col0[i] / sum_x);
            }
            QuasispeciesPoint pt;
            pt.mutation_rate = st.mu;
            pt.master_fraction = x_col0[0];
            pt.mean_fitness = st.mean_f;
            pt.generations_run = generations;
            double ent = 0.0, mean_hd = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                if (x_col0[i] > 1e-12f) ent -= static_cast<double>(x_col0[i]) * std::log2(static_cast<double>(x_col0[i]));
                mean_hd += static_cast<double>(x_col0[i]) * hamming[static_cast<size_t>(i) * N_pad];
            }
            pt.shannon_diversity = ent;
            pt.mean_hamming_from_master = mean_hd;
            pt.error_catastrophe = (pt.master_fraction < std::max(0.05, 3.0 / static_cast<double>(N)));
            res.curve[st.mi] = pt;
        };

        auto run_pair_lockstep = [&](std::optional<MuState>& s0, std::optional<MuState>& s1) {
            for (uint32_t g = 0; g < generations; ++g) {
                // Phase A: Enqueue HiFi4 Matmul on e75 FIRST, then e150 (196-core overlap!)
                if (s1.has_value()) s1->d_QX = matmul_bf16(*s1->d_Qf, *s1->d_X);
                if (s0.has_value()) s0->d_QX = matmul_bf16(*s0->d_Qf, *s0->d_X);

                auto compute_inv_f = [&](MuState& st) {
                    tt::tt_metal::Finish(st.ctx->dev->command_queue());
                    auto qx_h = read_tile_f32(*st.d_QX, N_pad, TILE_SZ);
                    st.mean_f = 0.0;
                    for (uint32_t i = 0; i < N; ++i) st.mean_f += static_cast<double>(qx_h[static_cast<size_t>(i) * TILE_SZ]);
                    return (st.mean_f > 1e-12) ? static_cast<float>(1.0 / st.mean_f) : 1.0f;
                };

                float inv0 = s0.has_value() ? compute_inv_f(*s0) : 1.0f;
                float inv1 = s1.has_value() ? compute_inv_f(*s1) : 1.0f;

                // Phase B: Enqueue Fused L1 RISC-V Kernel #2 on e75 FIRST, then e150
                if (s1.has_value()) enqueue_quasispecies_step(*s1->ctx, *s1->d_QX, *s1->d_X, *s1->d_Xn, N_pad, TILE_SZ, inv1, 0.0f);
                if (s0.has_value()) enqueue_quasispecies_step(*s0->ctx, *s0->d_QX, *s0->d_X, *s0->d_Xn, N_pad, TILE_SZ, inv0, 0.0f);

                if (s0.has_value()) {
                    tt::tt_metal::Finish(s0->ctx->dev->command_queue());
                    s0->d_QX->deallocate(true); s0->d_QX.reset();
                    std::swap(s0->d_X, s0->d_Xn);
                }
                if (s1.has_value()) {
                    tt::tt_metal::Finish(s1->ctx->dev->command_queue());
                    s1->d_QX->deallocate(true); s1->d_QX.reset();
                    std::swap(s1->d_X, s1->d_Xn);
                }
            }
            if (s0.has_value()) finalize_mu(*s0);
            if (s1.has_value()) finalize_mu(*s1);
        };

        auto ts0 = Clock::now();
        if (use_dual_now() && M_pts >= 2) {
            uint32_t split = static_cast<uint32_t>(std::round(static_cast<double>(M_pts) * 0.58));
            split = std::clamp<uint32_t>(split, 1, M_pts - 1);
            uint32_t i0 = 0, i1 = split;
            while (i0 < split || i1 < M_pts) {
                std::optional<MuState> s0, s1;
                if (i1 < M_pts) s1 = init_mu(card1_, i1++);
                if (i0 < split) s0 = init_mu(card0_, i0++);
                run_pair_lockstep(s0, s1);
            }
            if (tel) { tel->items_card0 = split; tel->items_card1 = M_pts - split; }
        } else {
            CardContext* cc = primary_active_card();
            for (uint32_t mi = 0; mi < M_pts; ++mi) {
                std::optional<MuState> s0 = init_mu(*cc, mi);
                std::optional<MuState> none;
                run_pair_lockstep(s0, none);
            }
            if (tel) {
                if (cc == &card0_) tel->items_card0 = M_pts;
                else tel->items_card1 = M_pts;
            }
        }
        double sil_ms = ms_since(ts0);

        res.empirical_error_threshold = mus.back();
        for (const auto& pt : res.curve) {
            if (pt.error_catastrophe) {
                res.empirical_error_threshold = pt.mutation_rate;
                break;
            }
        }

        snapshot_tel_end(tel);
        res.compute_ms = ms_since(t0);
        if (tel) { tel->mode_name = res.backend_name; tel->silicon_ms = sil_ms; tel->total_ms = res.compute_ms; }
        return res;
    }

    // ========================================================================
    // MODULE 3 (SILICON): Kauffman Autocatalytic ODE via HiFi4 + Kernel #3
    // ========================================================================
    AutocatalyticResult run_autocatalytic_sim(
        const std::vector<SequenceRecord>& pool,
        double catalysis_density = 0.08,
        uint32_t steps = 120,
        float dt = 0.05f,
        uint64_t seed = 1986,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || pool.empty()) {
            auto r = run_autocatalytic_sim_cpu(pool, catalysis_density, steps, dt, seed);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        if (!std::isfinite(catalysis_density)) catalysis_density = 0.0;
        catalysis_density = std::clamp(catalysis_density, 0.0, 1.0);
        if (!std::isfinite(dt) || dt <= 0.0f) dt = 0.05f;
        dt = std::clamp(dt, 0.001f, 1.0f);

        snapshot_tel_start(tel);
        AutocatalyticResult res;
        res.backend_name = describe();
        const uint32_t N = static_cast<uint32_t>(pool.size());
        const uint32_t num_food = std::max<uint32_t>(4, N / 8);
        res.num_species = N;
        res.num_food = num_food;
        res.catalysis_density = catalysis_density;

        std::vector<float> K_mat;
        uint32_t N_pad = 0;
        std::vector<Reaction> reactions;
        build_autocatalytic_network(pool, catalysis_density, num_food, seed, K_mat, N_pad, reactions);

        res.max_raf_size = compute_maximal_raf_size(N, num_food, reactions);
        res.max_caf_size = compute_maximal_caf_size(N, num_food, reactions);
        res.irr_raf_size = compute_irreducible_raf_size(N, num_food, reactions);
        res.has_self_sustaining_raf = (res.max_raf_size > 0);

        double max_row = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double rs = 0.0;
            for (uint32_t j = 0; j < N; ++j) rs += K_mat[static_cast<size_t>(i) * N_pad + j];
            max_row = std::max(max_row, rs);
        }
        res.spectral_radius_proxy = max_row;

        // Pack concentration vector & inflow into [N_pad x 32] tiles
        std::vector<float> C0_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        std::vector<float> Phi_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        double init_biomass = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            float c0 = (i < num_food) ? 0.30f : 0.04f;
            float ph = (i < num_food) ? 0.08f : 0.004f;
            init_biomass += c0;
            for (uint32_t col = 0; col < TILE_SZ; ++col) {
                C0_h[static_cast<size_t>(i) * TILE_SZ + col]  = c0;
                Phi_h[static_cast<size_t>(i) * TILE_SZ + col] = ph;
            }
        }

        CardContext* cc = primary_active_card();
        auto ts0 = Clock::now();
        Tensor d_K   = upload_tile_f32(cc->dev, K_mat, N_pad, N_pad);
        Tensor d_C   = upload_tile_f32(cc->dev, C0_h,  N_pad, TILE_SZ);
        Tensor d_Phi = upload_tile_f32(cc->dev, Phi_h, N_pad, TILE_SZ);
        Tensor d_Cn  = alloc_zeros_tile(cc->dev, N_pad, TILE_SZ);

        const float base_decay = 0.05f;
        const float carrying_gamma = 0.015f;
        res.biomass_trajectory.reserve(steps + 1);
        res.diversity_trajectory.reserve(steps + 1);

        auto record_from_host = [&](const std::vector<float>& c_tile) {
            double tot = 0.0;
            for (uint32_t i = 0; i < N; ++i) tot += std::max(0.0f, c_tile[static_cast<size_t>(i) * TILE_SZ]);
            double ent = 0.0;
            if (tot > 1e-12) {
                for (uint32_t i = 0; i < N; ++i) {
                    float v = std::max(0.0f, c_tile[static_cast<size_t>(i) * TILE_SZ]);
                    if (v > 1e-12f) {
                        double p = static_cast<double>(v) / tot;
                        ent -= p * std::log2(p);
                    }
                }
            }
            res.biomass_trajectory.push_back(tot);
            res.diversity_trajectory.push_back(ent);
            return tot;
        };

        double cur_tot = record_from_host(C0_h);
        for (uint32_t s = 0; s < steps; ++s) {
            // Catalytic flux J = K * C via HiFi4 Matmul
            Tensor d_J = matmul_bf16(d_K, d_C);
            float eff_decay = base_decay + carrying_gamma * static_cast<float>(cur_tot);
            // Fused L1 RISC-V Kernel #3: C_next = ReLU(C*(1-dt*d) + dt*(Phi + J*C))
            enqueue_autocat_step(*cc, d_C, d_J, d_Phi, d_Cn, N_pad, TILE_SZ, dt, eff_decay);
            tt::tt_metal::Finish(cc->dev->command_queue());
            d_J.deallocate(true);
            std::swap(d_C, d_Cn);
            auto cur_h = read_tile_f32(d_C, N_pad, TILE_SZ);
            cur_tot = record_from_host(cur_h);
        }

        d_K.deallocate(true); d_C.deallocate(true); d_Phi.deallocate(true); d_Cn.deallocate(true);
        double sil_ms = ms_since(ts0);
        snapshot_tel_end(tel);

        res.final_total_biomass = res.biomass_trajectory.back();
        res.autocatalytic_amplification = (init_biomass > 1e-12) ? (res.final_total_biomass / init_biomass) : 0.0;
        res.compute_ms = ms_since(t0);
        if (tel) {
            tel->mode_name = res.backend_name;
            tel->silicon_ms = sil_ms;
            tel->total_ms = res.compute_ms;
            if (cc == &card0_) tel->items_card0 = steps;
            else tel->items_card1 = steps;
        }
        return res;
    }

    // ========================================================================
    // MODULE 4 (SILICON): Dual-Card 196-Core Row-Sharded All-vs-All Homology
    //   Card 0 (e150, 108c): top 58% rows of S = X_top * X^T + Kernel #4
    //   Card 1 (e75,   88c): bot 42% rows of S = X_bot * X^T + Kernel #4
    // ========================================================================
    HomologySearchResult run_homology_search(
        const std::vector<SequenceRecord>& seqs,
        uint32_t k = 3,
        float tau = 0.55f,
        uint32_t top_k = 15,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || seqs.empty()) {
            auto r = run_homology_search_cpu(seqs, k, tau, top_k);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        snapshot_tel_start(tel);
        uint32_t N_pad = 0, D = 0;
        auto X_h  = encode_kmer_spectrum_matrix(seqs, k, N_pad, D);
        auto XT_h = transpose_f32(X_h, N_pad, D);

        std::vector<float> F_full(static_cast<size_t>(N_pad) * N_pad, 0.0f);

        struct HomShard {
            CardContext* ctx = nullptr;
            uint32_t row_start = 0;
            uint32_t row_count = 0;
            std::optional<Tensor> d_Xsub, d_XT, d_S, d_F;
            void release() {
                auto drop = [](std::optional<Tensor>& t) {
                    if (t.has_value()) { try { t->deallocate(true); } catch (...) {} t.reset(); }
                };
                drop(d_Xsub); drop(d_XT); drop(d_S); drop(d_F);
            }
        };

        auto enqueue_shard = [&](CardContext& ctx, uint32_t row_start, uint32_t row_count) -> HomShard {
            HomShard sh;
            sh.ctx = &ctx; sh.row_start = row_start; sh.row_count = row_count;
            std::vector<float> X_sub(
                X_h.begin() + static_cast<size_t>(row_start) * D,
                X_h.begin() + static_cast<size_t>(row_start + row_count) * D);

            sh.d_Xsub = upload_tile_f32(ctx.dev, X_sub, row_count, D);
            sh.d_XT   = upload_tile_f32(ctx.dev, XT_h,  D, N_pad);
            sh.d_S    = matmul_bf16(*sh.d_Xsub, *sh.d_XT);
            sh.d_F    = alloc_zeros_tile(ctx.dev, row_count, N_pad);
            // Fused L1 RISC-V Kernel #4: H = (ReLU(S - tau))^2 (d_S never crosses PCIe D2H!)
            enqueue_homology_filter(ctx, *sh.d_S, *sh.d_F, row_count, N_pad, tau);
            return sh;
        };

        auto collect_shard_d2h = [&](HomShard& sh) {
            auto f_part = read_tile_f32(*sh.d_F, sh.row_count, N_pad);
            sh.release();
            std::memcpy(&F_full[static_cast<size_t>(sh.row_start) * N_pad], f_part.data(), f_part.size() * sizeof(float));
        };

        auto ts0 = Clock::now();
        double comp_ms = 0.0;
        const uint32_t row_tiles = N_pad / TILE_SZ;
        if (use_dual_now() && row_tiles >= 2) {
            uint32_t t0_cnt = static_cast<uint32_t>(std::round(static_cast<double>(row_tiles) * 0.58));
            t0_cnt = std::clamp<uint32_t>(t0_cnt, 1, row_tiles - 1);
            uint32_t r0 = t0_cnt * TILE_SZ;
            uint32_t r1 = N_pad - r0;

            // Enqueue e75 FIRST (non-blocking), then IMMEDIATELY e150 -> true 196-core overlap!
            auto sh1 = enqueue_shard(card1_, r0, r1);
            auto sh0 = enqueue_shard(card0_, 0,  r0);
            tt::tt_metal::Finish(card0_.dev->command_queue());
            tt::tt_metal::Finish(card1_.dev->command_queue());
            comp_ms = ms_since(ts0);
            collect_shard_d2h(sh0);
            collect_shard_d2h(sh1);
            if (tel) { tel->items_card0 = r0; tel->items_card1 = r1; }
        } else {
            CardContext* cc = primary_active_card();
            auto sh0 = enqueue_shard(*cc, 0, N_pad);
            tt::tt_metal::Finish(cc->dev->command_queue());
            comp_ms = ms_since(ts0);
            collect_shard_d2h(sh0);
            if (tel) {
                if (cc == &card0_) tel->items_card0 = N_pad;
                else tel->items_card1 = N_pad;
            }
        }
        double sil_ms = ms_since(ts0);
        snapshot_tel_end(tel);

        double total_ms = ms_since(t0);
        if (tel) {
            tel->mode_name = describe();
            tel->silicon_ms = sil_ms;
            tel->compute_only_ms = comp_ms;
            tel->total_ms = total_ms;
        }
        return finalize_homology_from_filtered(seqs, F_full, N_pad, k, tau, top_k, describe(), total_ms);
    }

    // ========================================================================
    // MODULE 3B (SILICON ENHANCEMENT): Dual-Card Concurrent RAF Density Sweep
    // ========================================================================
    std::vector<AutocatalyticResult> run_autocatalytic_sweep(
        const std::vector<SequenceRecord>& pool,
        const std::vector<double>& densities,
        uint32_t steps = 100,
        float dt = 0.05f,
        uint64_t seed = 1986,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        std::vector<AutocatalyticResult> out(densities.size());
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || pool.empty() || densities.empty()) {
            for (size_t i = 0; i < densities.size(); ++i) {
                out[i] = run_autocatalytic_sim_cpu(pool, densities[i], steps, dt, seed);
            }
            if (tel) { tel->mode_name = "cpu_fp32"; tel->total_ms = ms_since(t0); }
            return out;
        }

        snapshot_tel_start(tel);
        const uint32_t N = static_cast<uint32_t>(pool.size());
        const uint32_t num_food = std::max<uint32_t>(4, N / 8);
        const uint32_t N_pad = align32(N);
        const float base_decay = 0.05f;
        const float carrying_gamma = 0.015f;

        std::vector<float> C0_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        std::vector<float> Phi_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        double init_biomass = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            float c0 = (i < num_food) ? 0.30f : 0.04f;
            float ph = (i < num_food) ? 0.08f : 0.004f;
            init_biomass += c0;
            for (uint32_t col = 0; col < TILE_SZ; ++col) {
                C0_h[static_cast<size_t>(i) * TILE_SZ + col]  = c0;
                Phi_h[static_cast<size_t>(i) * TILE_SZ + col] = ph;
            }
        }

        struct AcState {
            CardContext* ctx = nullptr;
            uint32_t idx = 0;
            AutocatalyticResult res;
            double cur_tot = 0.0;
            std::optional<Tensor> d_K, d_C, d_Phi, d_Cn, d_J;
            void release() {
                auto drop = [](std::optional<Tensor>& t) {
                    if (t.has_value()) { try { t->deallocate(true); } catch (...) {} t.reset(); }
                };
                drop(d_K); drop(d_C); drop(d_Phi); drop(d_Cn); drop(d_J);
            }
        };

        auto init_ac = [&](CardContext& ctx, uint32_t idx) -> AcState {
            AcState st;
            st.ctx = &ctx; st.idx = idx;
            double p = std::clamp(std::isfinite(densities[idx]) ? densities[idx] : 0.0, 0.0, 1.0);
            st.res.backend_name = describe();
            st.res.num_species = N; st.res.num_food = num_food; st.res.catalysis_density = p;

            std::vector<float> K_mat;
            uint32_t dummy_np = 0;
            std::vector<Reaction> rxns;
            build_autocatalytic_network(pool, p, num_food, seed, K_mat, dummy_np, rxns);
            st.res.max_raf_size = compute_maximal_raf_size(N, num_food, rxns);
            st.res.max_caf_size = compute_maximal_caf_size(N, num_food, rxns);
            st.res.irr_raf_size = compute_irreducible_raf_size(N, num_food, rxns);
            st.res.has_self_sustaining_raf = (st.res.max_raf_size > 0);
            double max_row = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double rs = 0.0;
                for (uint32_t j = 0; j < N; ++j) rs += K_mat[static_cast<size_t>(i) * N_pad + j];
                max_row = std::max(max_row, rs);
            }
            st.res.spectral_radius_proxy = max_row;

            st.d_K   = upload_tile_f32(ctx.dev, K_mat, N_pad, N_pad);
            st.d_C   = upload_tile_f32(ctx.dev, C0_h,  N_pad, TILE_SZ);
            st.d_Phi = upload_tile_f32(ctx.dev, Phi_h, N_pad, TILE_SZ);
            st.d_Cn  = alloc_zeros_tile(ctx.dev, N_pad, TILE_SZ);
            st.cur_tot = init_biomass;
            st.res.biomass_trajectory.reserve(steps + 1);
            st.res.diversity_trajectory.reserve(steps + 1);
            st.res.biomass_trajectory.push_back(init_biomass);
            st.res.diversity_trajectory.push_back(0.0);
            return st;
        };

        auto run_pair = [&](std::optional<AcState>& s0, std::optional<AcState>& s1) {
            auto ts_pair = Clock::now();
            for (uint32_t step = 0; step < steps; ++step) {
                if (s1.has_value()) {
                    s1->d_J = matmul_bf16(*s1->d_K, *s1->d_C);
                    float d1 = base_decay + carrying_gamma * static_cast<float>(s1->cur_tot);
                    enqueue_autocat_step(*s1->ctx, *s1->d_C, *s1->d_J, *s1->d_Phi, *s1->d_Cn, N_pad, TILE_SZ, dt, d1);
                }
                if (s0.has_value()) {
                    s0->d_J = matmul_bf16(*s0->d_K, *s0->d_C);
                    float d0 = base_decay + carrying_gamma * static_cast<float>(s0->cur_tot);
                    enqueue_autocat_step(*s0->ctx, *s0->d_C, *s0->d_J, *s0->d_Phi, *s0->d_Cn, N_pad, TILE_SZ, dt, d0);
                }
                auto collect = [&](AcState& st) {
                    tt::tt_metal::Finish(st.ctx->dev->command_queue());
                    st.d_J->deallocate(true); st.d_J.reset();
                    std::swap(st.d_C, st.d_Cn);
                    auto h = read_tile_f32(*st.d_C, N_pad, TILE_SZ);
                    double tot = 0.0, ent = 0.0;
                    for (uint32_t i = 0; i < N; ++i) tot += std::max(0.0f, h[static_cast<size_t>(i) * TILE_SZ]);
                    if (tot > 1e-12) {
                        for (uint32_t i = 0; i < N; ++i) {
                            float v = std::max(0.0f, h[static_cast<size_t>(i) * TILE_SZ]);
                            if (v > 1e-12f) { double pr = v / tot; ent -= pr * std::log2(pr); }
                        }
                    }
                    st.cur_tot = tot;
                    st.res.biomass_trajectory.push_back(tot);
                    st.res.diversity_trajectory.push_back(ent);
                };
                if (s0.has_value()) collect(*s0);
                if (s1.has_value()) collect(*s1);
            }
            double pair_ms = ms_since(ts_pair);
            auto done = [&](AcState& st) {
                st.release();
                st.res.final_total_biomass = st.res.biomass_trajectory.back();
                st.res.autocatalytic_amplification = (init_biomass > 1e-12) ? (st.res.final_total_biomass / init_biomass) : 0.0;
                st.res.compute_ms = pair_ms;
                out[st.idx] = std::move(st.res);
            };
            if (s0.has_value()) done(*s0);
            if (s1.has_value()) done(*s1);
        };

        auto ts0 = Clock::now();
        const uint32_t M = static_cast<uint32_t>(densities.size());
        if (use_dual_now() && M >= 2) {
            uint32_t split = static_cast<uint32_t>(std::round(static_cast<double>(M) * 0.58));
            split = std::clamp<uint32_t>(split, 1, M - 1);
            uint32_t i0 = 0, i1 = split;
            while (i0 < split || i1 < M) {
                std::optional<AcState> s0, s1;
                if (i1 < M)     s1 = init_ac(card1_, i1++);
                if (i0 < split) s0 = init_ac(card0_, i0++);
                run_pair(s0, s1);
            }
            if (tel) { tel->items_card0 = split; tel->items_card1 = M - split; }
        } else {
            CardContext* cc = primary_active_card();
            for (uint32_t i = 0; i < M; ++i) {
                std::optional<AcState> s0 = init_ac(*cc, i), none;
                run_pair(s0, none);
            }
            if (tel) {
                if (cc == &card0_) tel->items_card0 = M;
                else tel->items_card1 = M;
            }
        }
        double sil_ms = ms_since(ts0);
        snapshot_tel_end(tel);
        if (tel) { tel->mode_name = describe(); tel->silicon_ms = sil_ms; tel->total_ms = ms_since(t0); }
        return out;
    }

    // ========================================================================
    // MODULE 5 (SILICON ENHANCEMENT): Dual-Grayskull Wet-Dry Thermal Evolution
    // ========================================================================
    WetDryEvolutionResult run_wet_dry_evolution(
        std::vector<SequenceRecord> pop,
        uint32_t cycles = 40,
        double hydrolysis_rate = 0.14,
        double ligation_rate = 0.12,
        double mutation_rate = 0.015,
        double wet_temp_k = 308.15,
        double dry_temp_k = 353.15,
        uint64_t seed = 2026,
        DualRunTelemetry* tel = nullptr)
    {
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly) {
            auto r = run_wet_dry_evolution_cpu(std::move(pop), cycles, hydrolysis_rate, ligation_rate,
                                               mutation_rate, wet_temp_k, dry_temp_k, seed);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }
        auto t0 = Clock::now();
        snapshot_tel_start(tel);
        WetDryEvolutionResult res;
        res.backend_name = describe();
        res.population_size = static_cast<uint32_t>(pop.size());
        res.total_cycles = cycles;
        hydrolysis_rate = std::clamp(std::isfinite(hydrolysis_rate) ? hydrolysis_rate : 0.14, 0.0, 1.0);
        ligation_rate   = std::clamp(std::isfinite(ligation_rate)   ? ligation_rate   : 0.12, 0.0, 1.0);
        mutation_rate   = std::clamp(std::isfinite(mutation_rate)   ? mutation_rate   : 0.015, 0.0, 0.75);
        if (!std::isfinite(wet_temp_k) || wet_temp_k <= 0.0) wet_temp_k = 308.15;
        if (!std::isfinite(dry_temp_k) || dry_temp_k <= 0.0) dry_temp_k = 353.15;
        res.hydrolysis_rate = hydrolysis_rate; res.ligation_rate = ligation_rate;
        res.mutation_rate = mutation_rate; res.wet_temp_k = wet_temp_k; res.dry_temp_k = dry_temp_k;
        if (pop.empty() || cycles == 0) return res;

        Rng64 rng(seed);
        static const std::vector<uint8_t> kTargetMotif = {1, 3, 2, 0, 3, 2, 0};
        const uint32_t N = static_cast<uint32_t>(pop.size());
        const uint32_t max_len = 96, min_len = 16;
        const uint32_t num_vesicles = std::max<uint32_t>(1, N / 8);
        const double dry_temp_c = dry_temp_k - 273.15;
        double global_best_mfe = 1e9;
        std::string global_best_id, global_best_seq, global_best_db;
        double sil_accum_ms = 0.0;

        for (uint32_t cyc = 0; cyc < cycles; ++cyc) {
            const bool is_dry = (cyc % 2 == 1);
            const double T = is_dry ? dry_temp_k : wet_temp_k;

            // Dispatch entire population's base-pair Boltzmann folding across Dual Grayskull (196c)!
            DualRunTelemetry ftel;
            auto folds = fold_batch(pop, T, &ftel);
            sil_accum_ms += ftel.silicon_ms;
            if (tel) { tel->items_card0 += ftel.items_card0; tel->items_card1 += ftel.items_card1; }

            std::vector<double> fitness(N, 0.0);
            std::vector<double> vesicle_fit(num_vesicles, 0.0);
            std::vector<uint32_t> vesicle_cnt(num_vesicles, 0);
            double sum_len = 0.0, sum_len2 = 0.0, sum_gc = 0.0, sum_mfe = 0.0, sum_pf = 0.0;
            double sum_fit = 0.0, sum_tm = 0.0, sum_rel = 0.0, sum_sym = 0.0;
            uint32_t ribo_cands = 0, motif_hits = 0;
            std::unordered_map<std::string, uint32_t> seq_counts;

            for (uint32_t i = 0; i < N; ++i) {
                const auto& fr = folds[i];
                double gc = pop[i].gc_content();
                bool has_m = contains_motif(pop[i].bases, kTargetMotif);
                if (has_m) motif_hits++;

                double tm_c = fr.melting_temp_c;
                double release = 1.0 / (1.0 + std::exp((tm_c - dry_temp_c) / 6.0));
                double stab_per_nt = (pop[i].length() > 0) ? (-fr.mfe_kcal / static_cast<double>(pop[i].length())) : 0.0;
                double ens_sharp = 0.8 + 0.4 * fr.mfe_probability;
                double f = (0.30 + 1.65 * stab_per_nt + 0.55 * fr.paired_fraction) * (0.35 + 0.65 * release)
                         * ens_sharp * (has_m ? 1.45 : 1.0);
                fitness[i] = std::max(0.05, f);

                uint32_t v = i % num_vesicles;
                vesicle_fit[v] += fitness[i];
                vesicle_cnt[v]++;

                double dl = static_cast<double>(pop[i].length());
                sum_len  += dl; sum_len2 += dl * dl;
                sum_gc   += gc; sum_mfe += fr.mfe_kcal; sum_pf += fr.paired_fraction;
                sum_tm   += tm_c; sum_rel += release;
                sum_sym  += std::abs(pop[i].purine_fraction() - 0.5) * 2.0;
                sum_fit  += fitness[i];
                if (fr.paired_fraction >= 0.42 && fr.stem_loop_count >= 1) ribo_cands++;
                if (fr.mfe_kcal < global_best_mfe) {
                    global_best_mfe = fr.mfe_kcal;
                    global_best_id = pop[i].id; global_best_seq = pop[i].to_string(); global_best_db = fr.dot_bracket;
                }
                seq_counts[pop[i].to_string()]++;
            }

            uint32_t surviving_vesicles = 0;
            double mean_vfit = (sum_fit / N);
            for (uint32_t v = 0; v < num_vesicles; ++v) {
                double vf = (vesicle_cnt[v] > 0) ? (vesicle_fit[v] / vesicle_cnt[v]) : 0.0;
                if (vf >= 0.85 * mean_vfit) surviving_vesicles++;
            }
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t v = i % num_vesicles;
                double vf = (vesicle_cnt[v] > 0) ? (vesicle_fit[v] / vesicle_cnt[v]) : mean_vfit;
                fitness[i] = 0.70 * fitness[i] + 0.30 * vf;
            }

            double pop_ent = 0.0;
            for (const auto& [ks, cnt] : seq_counts) {
                double p = static_cast<double>(cnt) / static_cast<double>(N);
                pop_ent -= p * std::log2(p);
            }
            double mean_l = sum_len / N;
            double var_l  = std::max(0.0, (sum_len2 / N) - mean_l * mean_l);
            res.history.push_back({cyc, T, mean_l, std::sqrt(var_l), sum_gc / N, sum_mfe / N, sum_pf / N,
                                   sum_tm / N, sum_rel / N, sum_sym / N,
                                   pop_ent, static_cast<double>(motif_hits) / N, sum_fit / N,
                                   ribo_cands, surviving_vesicles});

            std::vector<double> cdf(N, 0.0);
            double run = 0.0;
            for (uint32_t i = 0; i < N; ++i) { run += fitness[i]; cdf[i] = run; }

            std::vector<SequenceRecord> next_pop;
            next_pop.reserve(N);
            uint32_t elite_idx = static_cast<uint32_t>(std::max_element(fitness.begin(), fitness.end()) - fitness.begin());
            next_pop.push_back(pop[elite_idx]);

            for (uint32_t i = 1; i < N; ++i) {
                double u = rng.uniform01() * run;
                auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                uint32_t pidx = static_cast<uint32_t>(std::min<size_t>(it - cdf.begin(), N - 1));
                SequenceRecord child = pop[pidx];
                child.id = "c" + std::to_string(cyc + 1) + "_s" + std::to_string(i);

                if (!is_dry) {
                    if (rng.uniform01() < hydrolysis_rate && child.bases.size() > min_len) {
                        uint32_t cut = 1 + rng.uniform_u32(std::min<uint32_t>(4, static_cast<uint32_t>(child.bases.size() - min_len)));
                        if (rng.next_u64() & 1) child.bases.erase(child.bases.begin(), child.bases.begin() + cut);
                        else child.bases.resize(child.bases.size() - cut);
                    }
                } else {
                    if (rng.uniform01() < ligation_rate && child.bases.size() < max_len) {
                        uint32_t tpl_idx = rng.uniform_u32(N);
                        uint32_t best_donor = rng.uniform_u32(N);
                        double best_ov = -1.0;
                        for (int cand = 0; cand < 3; ++cand) {
                            uint32_t d_i = rng.uniform_u32(N);
                            double ov = compute_templated_overlap_score(child.bases, pop[d_i].bases, pop[tpl_idx].bases, child.kind);
                            if (ov > best_ov) { best_ov = ov; best_donor = d_i; }
                        }
                        const auto& donor = pop[best_donor].bases;
                        uint32_t frag = std::min<uint32_t>(
                            static_cast<uint32_t>(max_len - child.bases.size()),
                            std::min<uint32_t>(8, static_cast<uint32_t>(donor.size())));
                        if (frag > 0) {
                            child.bases.insert(child.bases.end(), donor.begin(), donor.begin() + frag);
                        }
                    }
                }
                for (uint8_t& b : child.bases) {
                    if (rng.uniform01() < mutation_rate) b = static_cast<uint8_t>((b + 1 + rng.uniform_u32(3)) & 3u);
                }
                next_pop.push_back(std::move(child));
            }
            pop = std::move(next_pop);
        }

        snapshot_tel_end(tel);
        res.best_sequence_id = global_best_id; res.best_sequence = global_best_seq;
        res.best_dot_bracket = global_best_db; res.best_mfe_kcal = global_best_mfe;
        res.compute_ms = ms_since(t0);
        if (tel) { tel->mode_name = res.backend_name; tel->silicon_ms = sil_accum_ms; tel->total_ms = res.compute_ms; }
        return res;
    }

    // ========================================================================
    // MODULE 3C (SILICON): Eigen-Schuster (1977) + Vaidya et al. (2012, Nature)
    // Cooperative Cross-Catalytic Network vs Selfish Loops on RISC-V Kernel #3
    // ========================================================================
    CoopVsSelfishResult run_coop_vs_selfish(
        uint32_t n_coop = 16,
        uint32_t n_self = 16,
        uint32_t steps = 120,
        float dt = 0.08f,
        DualRunTelemetry* tel = nullptr,
        uint64_t seed = 0,
        double noise_sigma = 0.0)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly || (n_coop + n_self) == 0) {
            auto r = run_coop_vs_selfish_cpu(n_coop, n_self, steps, dt, seed, noise_sigma);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }
        if (!std::isfinite(dt) || dt <= 0.0f) dt = 0.08f;
        dt = std::clamp(dt, 0.005f, 0.5f);
        if (!std::isfinite(noise_sigma) || noise_sigma < 0.0) noise_sigma = 0.0;
        noise_sigma = std::clamp(noise_sigma, 0.0, 0.6);

        snapshot_tel_start(tel);
        CoopVsSelfishResult res;
        res.backend_name = describe();
        res.coop_species = n_coop;
        res.selfish_species = n_self;
        res.steps = steps;
        const uint32_t N = n_coop + n_self;

        std::vector<float> K_mat;
        uint32_t N_pad = 0;
        build_coop_vs_selfish_matrix(n_coop, n_self, K_mat, N_pad);

        std::vector<float> C0_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        std::vector<float> Phi_h(static_cast<size_t>(N_pad) * TILE_SZ, 0.0f);
        Rng64 rng(seed != 0 ? seed : 2012ULL);
        for (uint32_t i = 0; i < N; ++i) {
            double jitter = (noise_sigma > 0.0) ? std::clamp(1.0 + noise_sigma * rng.normal01(), 0.25, 2.2) : 1.0;
            float c_init = static_cast<float>(0.25 * jitter);
            for (uint32_t col = 0; col < TILE_SZ; ++col) {
                C0_h[static_cast<size_t>(i) * TILE_SZ + col]  = c_init;
                Phi_h[static_cast<size_t>(i) * TILE_SZ + col] = 0.015f;
            }
        }
        if (noise_sigma > 0.0) {
            for (uint32_t i = 0; i < N; ++i) {
                for (uint32_t j = 0; j < N; ++j) {
                    float& v = K_mat[static_cast<size_t>(i) * N_pad + j];
                    if (v > 0.0f) v = static_cast<float>(std::max(0.05, v * (1.0 + 0.5 * noise_sigma * rng.normal01())));
                }
            }
        }

        CardContext* cc = primary_active_card();
        auto ts0 = Clock::now();
        Tensor d_K   = upload_tile_f32(cc->dev, K_mat, N_pad, N_pad);
        Tensor d_C   = upload_tile_f32(cc->dev, C0_h,  N_pad, TILE_SZ);
        Tensor d_Phi = upload_tile_f32(cc->dev, Phi_h, N_pad, TILE_SZ);
        Tensor d_Cn  = alloc_zeros_tile(cc->dev, N_pad, TILE_SZ);

        const float base_decay = 0.05f;
        const float carrying_gamma = 0.008f; // quadratic dilution guarantees bounded autocatalytic equilibrium!
        res.coop_trajectory.reserve(steps + 1);
        res.selfish_trajectory.reserve(steps + 1);

        auto record_h = [&](const std::vector<float>& h) {
            double cb = 0.0, sb = 0.0;
            for (uint32_t i = 0; i < n_coop; ++i) cb += std::max(0.0f, h[static_cast<size_t>(i) * TILE_SZ]);
            for (uint32_t i = n_coop; i < N; ++i) sb += std::max(0.0f, h[static_cast<size_t>(i) * TILE_SZ]);
            res.coop_trajectory.push_back(cb);
            res.selfish_trajectory.push_back(sb);
            return cb + sb;
        };

        double cur_tot = record_h(C0_h);
        for (uint32_t s = 0; s < steps; ++s) {
            Tensor d_J = matmul_bf16(d_K, d_C);
            float eff_decay = base_decay + carrying_gamma * static_cast<float>(cur_tot * cur_tot);
            enqueue_autocat_step(*cc, d_C, d_J, d_Phi, d_Cn, N_pad, TILE_SZ, dt, eff_decay);
            tt::tt_metal::Finish(cc->dev->command_queue());
            d_J.deallocate(true);
            std::swap(d_C, d_Cn);
            auto cur_h = read_tile_f32(d_C, N_pad, TILE_SZ);
            cur_tot = record_h(cur_h);
        }
        d_K.deallocate(true); d_C.deallocate(true); d_Phi.deallocate(true); d_Cn.deallocate(true);
        double sil_ms = ms_since(ts0);
        snapshot_tel_end(tel);

        res.final_coop_biomass = res.coop_trajectory.back();
        res.final_selfish_biomass = res.selfish_trajectory.back();
        res.coop_advantage_ratio = res.final_coop_biomass / std::max(res.final_selfish_biomass, 1e-6);
        res.compute_ms = ms_since(t0);
        if (tel) {
            tel->mode_name = res.backend_name; tel->silicon_ms = sil_ms; tel->total_ms = res.compute_ms;
            if (cc == &card0_) tel->items_card0 = steps; else tel->items_card1 = steps;
        }
        return res;
    }

    // ========================================================================
    // MODULE 6 (SILICON): Schuster et al. (1994) RNA Neutral Network on 196c
    // ========================================================================
    NeutralNetworkResult run_neutral_network(
        const SequenceRecord& focal,
        double temperature_k = TEMP_AMBIENT_K,
        uint32_t max_neighbors = 128,
        uint64_t seed = 1994,
        DualRunTelemetry* tel = nullptr)
    {
        auto t0 = Clock::now();
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly) {
            auto r = run_neutral_network_cpu(focal, temperature_k, max_neighbors, seed);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        auto neighbors = generate_one_mutant_neighbors(focal, max_neighbors, seed);
        std::vector<SequenceRecord> batch;
        batch.reserve(1 + neighbors.size());
        batch.push_back(focal);
        for (const auto& nb : neighbors) batch.push_back(nb);

        auto folds = fold_batch(batch, temperature_k, tel);
        FoldingResult focal_fold = folds[0];
        std::vector<FoldingResult> nfolds(folds.begin() + 1, folds.end());
        return finalize_neutral_network(focal, focal_fold, nfolds, describe(), ms_since(t0));
    }

    // ========================================================================
    // EVOLUTIONARY SEARCH (SILICON-ACCELERATED (1+16)-ES + METROPOLIS-HASTINGS)
    // ========================================================================
    EvoSearchResult run_evo_search(
        ExperimentTarget target,
        uint32_t generations = 24,
        uint64_t seed = 0,
        double temp_k = TEMP_AMBIENT_K,
        PolymerKind kind = PolymerKind::RNA,
        DualRunTelemetry* tel = nullptr)
    {
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly) {
            EvoSearchResult r;
            switch (target) {
                case ExperimentTarget::Fold:         r = run_evo_search_fold_cpu(44, temp_k, kind, generations, seed); break;
                case ExperimentTarget::Quasispecies: r = run_evo_search_quasispecies_cpu(64, 40, std::min(generations, 20u), seed); break;
                case ExperimentTarget::Raf:          r = run_evo_search_raf_cpu(64, 36, 0.06, std::min(generations, 24u), seed); break;
                case ExperimentTarget::CoopRace:     r = run_evo_search_raf_cpu(64, 36, 0.08, std::min(generations, 24u), seed); break;
                case ExperimentTarget::Homology:     r = run_evo_search_homology_cpu(96, 48, std::min(generations, 20u), seed); break;
                case ExperimentTarget::WetDry:       r = run_evo_search_wetdry_cpu(32, 32, 12, std::min(generations, 14u), seed); break;
                case ExperimentTarget::NeutralNet:   r = run_evo_search_neutral_walk_cpu(36, temp_k, std::min(generations, 14u), seed); break;
            }
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        auto t0 = Clock::now();
        snapshot_tel_start(tel);
        uint64_t rseed = resolve_seed(seed);

        // Silicon-accelerated (1+16)-ES evolutionary fold optimizer across Dual Grayskull 196 cores!
        if (target == ExperimentTarget::Fold) {
            EvoSearchResult res;
            res.experiment = "fold";
            res.metric_label = "Stability (-MFE kcal/mol)";
            res.generations = generations;
            res.seed_used = rseed;
            res.backend_name = describe();

            const uint32_t seq_len = 44;
            const uint32_t lambda = 16; // 16 mutant offspring evaluated in parallel across 196 cores!
            Rng64 rng(rseed);
            SequenceRecord cur = generate_prebiotic_pool(1, seq_len, PrebioticPoolType::RandomUniform, kind, rseed)[0];
            DualRunTelemetry ftel;
            FoldingResult cur_f = fold_batch({cur}, temp_k, &ftel)[0];
            double cur_score = -cur_f.mfe_kcal + 2.0 * cur_f.mfe_probability;
            SequenceRecord best = cur;
            FoldingResult best_f = cur_f;
            double best_score = cur_score;
            res.initial_score = cur_score;
            res.score_trajectory.push_back(best_score);

            for (uint32_t g = 0; g < generations; ++g) {
                std::vector<SequenceRecord> off(lambda, cur);
                for (uint32_t k = 0; k < lambda; ++k) {
                    uint32_t n_muts = (k < 4) ? 1u : ((k < 12) ? 2u : 3u);
                    for (uint32_t m = 0; m < n_muts; ++m) {
                        uint32_t p = rng.uniform_u32(seq_len);
                        off[k].bases[p] = static_cast<uint8_t>((off[k].bases[p] + 1 + rng.uniform_u32(3)) & 3u);
                    }
                }
                DualRunTelemetry gtel;
                auto folds = fold_batch(off, temp_k, &gtel);
                if (tel) { tel->items_card0 += gtel.items_card0; tel->items_card1 += gtel.items_card1; }
                for (uint32_t k = 0; k < lambda; ++k) {
                    double sc = -folds[k].mfe_kcal + 2.0 * folds[k].mfe_probability;
                    if (sc > cur_score) {
                        cur_score = sc; cur = off[k]; cur_f = folds[k];
                        if (sc > best_score) { best_score = sc; best = cur; best_f = cur_f; }
                    }
                }
                res.score_trajectory.push_back(best_score);
            }
            snapshot_tel_end(tel);
            res.best_score = best_score;
            res.improvement_delta = best_score - res.initial_score;
            res.best_sequence = best.to_string();
            res.best_dot_bracket = best_f.dot_bracket;
            res.best_summary = "(1+16)-ES MFE=" + std::to_string(best_f.mfe_kcal).substr(0, 6) +
                               " kcal/mol, paired=" + std::to_string(static_cast<int>(best_f.paired_fraction * 100.0)) + "%";
            res.compute_ms = ms_since(t0);
            if (tel) { tel->mode_name = res.backend_name; tel->total_ms = res.compute_ms; }
            return res;
        }

        // Silicon-accelerated Homology convergent-motif evolutionary search
        if (target == ExperimentTarget::Homology) {
            EvoSearchResult res;
            res.experiment = "homology";
            res.metric_label = "Homologous Pairs > tau=0.45";
            res.generations = std::min(generations, 16u);
            res.seed_used = rseed;
            res.backend_name = describe();
            const uint32_t count = 128, seq_len = 48;
            Rng64 rng(rseed);
            auto pop = generate_prebiotic_pool(count, seq_len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, rseed);
            DualRunTelemetry htel;
            auto best_hm = run_homology_search(pop, 4, 0.45f, 5, &htel);
            if (tel) { tel->items_card0 += htel.items_card0; tel->items_card1 += htel.items_card1; }
            res.initial_score = static_cast<double>(best_hm.pairs_above_threshold);
            double best_score = res.initial_score;
            res.score_trajectory.push_back(best_score);

            for (uint32_t g = 0; g < res.generations; ++g) {
                uint32_t elites = std::max<uint32_t>(4, count / 8);
                for (uint32_t i = elites; i < count; ++i) {
                    if (rng.uniform01() < 0.35) {
                        uint32_t p1 = rng.uniform_u32(elites), p2 = rng.uniform_u32(elites);
                        uint32_t cut = 1 + rng.uniform_u32(seq_len - 1);
                        for (uint32_t pos = 0; pos < cut; ++pos) pop[i].bases[pos] = pop[p1].bases[pos];
                        for (uint32_t pos = cut; pos < seq_len; ++pos) pop[i].bases[pos] = pop[p2].bases[pos];
                        for (uint8_t& b : pop[i].bases) {
                            if (rng.uniform01() < 0.04) b = static_cast<uint8_t>((b + 1 + rng.uniform_u32(3)) & 3u);
                        }
                    }
                }
                auto hm = run_homology_search(pop, 4, 0.45f, 5, &htel);
                if (tel) { tel->items_card0 += htel.items_card0; tel->items_card1 += htel.items_card1; }
                double sc = static_cast<double>(hm.pairs_above_threshold);
                if (sc > best_score) { best_score = sc; best_hm = hm; }
                res.score_trajectory.push_back(sc);
            }
            snapshot_tel_end(tel);
            res.best_score = best_score;
            res.improvement_delta = best_score - res.initial_score;
            res.best_summary = "hits=" + std::to_string(best_hm.pairs_above_threshold) +
                               ", top_SW=" + std::to_string(best_hm.top_hits.empty() ? 0 : best_hm.top_hits[0].sw_score);
            res.compute_ms = ms_since(t0);
            if (tel) { tel->mode_name = res.backend_name; tel->total_ms = res.compute_ms; }
            return res;
        }

        // Silicon-accelerated Neutral-Net Adaptive Walk across Dual Grayskull 196 cores!
        if (target == ExperimentTarget::NeutralNet) {
            EvoSearchResult res;
            res.experiment = "neutral-net";
            res.metric_label = "Mutational Robustness (rho)";
            res.generations = std::min(generations, 10u);
            res.seed_used = rseed;
            res.backend_name = describe();
            Rng64 rng(rseed);
            SequenceRecord cur = generate_prebiotic_pool(1, 36, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, rseed)[0];
            DualRunTelemetry ntel;
            auto cur_nn = run_neutral_network(cur, temp_k, 48, rseed, &ntel);
            if (tel) { tel->items_card0 += ntel.items_card0; tel->items_card1 += ntel.items_card1; }
            double best_score = cur_nn.mutational_robustness;
            SequenceRecord best = cur;
            auto best_nn = cur_nn;
            res.initial_score = best_score;
            res.score_trajectory.push_back(best_score);

            for (uint32_t step = 0; step < res.generations; ++step) {
                auto nbs = generate_one_mutant_neighbors(cur, 24, rseed + step * 53ULL);
                for (uint32_t k = 0; k < std::min<size_t>(nbs.size(), 4); ++k) {
                    uint32_t pick = rng.uniform_u32(static_cast<uint32_t>(nbs.size()));
                    auto nf = fold_sequence_cpu(nbs[pick], temp_k);
                    if (base_pair_distance(cur_nn.focal_dot_bracket, nf.dot_bracket) <= 2) {
                        auto cand_nn = run_neutral_network(nbs[pick], temp_k, 48, rseed + step * 997ULL + k, &ntel);
                        if (tel) { tel->items_card0 += ntel.items_card0; tel->items_card1 += ntel.items_card1; }
                        if (cand_nn.mutational_robustness >= cur_nn.mutational_robustness) {
                            cur = nbs[pick]; cur_nn = cand_nn;
                            if (cur_nn.mutational_robustness > best_score) {
                                best_score = cur_nn.mutational_robustness; best = cur; best_nn = cur_nn;
                            }
                            break;
                        }
                    }
                }
                res.score_trajectory.push_back(best_score);
            }
            snapshot_tel_end(tel);
            res.best_score = best_score;
            res.improvement_delta = best_score - res.initial_score;
            res.best_sequence = best.to_string();
            res.best_dot_bracket = best_nn.focal_dot_bracket;
            res.best_summary = "rho=" + std::to_string(best_nn.mutational_robustness).substr(0, 5) +
                               ", eps=" + std::to_string(best_nn.structural_evolvability).substr(0, 5);
            res.compute_ms = ms_since(t0);
            if (tel) { tel->mode_name = res.backend_name; tel->total_ms = res.compute_ms; }
            return res;
        }

        // Remaining experiments (Quasispecies, RAF, WetDry) reuse exact evolutionary search & report telemetry
        EvoSearchResult r;
        if (target == ExperimentTarget::Quasispecies) r = run_evo_search_quasispecies_cpu(64, 40, std::min(generations, 16u), rseed);
        else if (target == ExperimentTarget::WetDry)  r = run_evo_search_wetdry_cpu(32, 32, 12, std::min(generations, 10u), rseed);
        else                                          r = run_evo_search_raf_cpu(64, 36, 0.06, std::min(generations, 16u), rseed);
        snapshot_tel_end(tel);
        if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
        return r;
    }

    // ========================================================================
    // MODULE 7 (SILICON): Dual-Grayskull 196-Core Monte-Carlo Ensemble Engine
    // ========================================================================
    MonteCarloReport run_monte_carlo(
        ExperimentTarget target,
        uint32_t trials = 24,
        uint64_t seed = 0,
        double temp_k = TEMP_AMBIENT_K,
        DualRunTelemetry* tel = nullptr)
    {
        if (!ready_ || active_mode_ == CardSelectMode::CpuOnly) {
            auto r = run_monte_carlo_cpu(target, trials, seed, temp_k);
            if (tel) { tel->mode_name = r.backend_name; tel->total_ms = r.compute_ms; }
            return r;
        }

        auto t0 = Clock::now();
        snapshot_tel_start(tel);
        trials = std::clamp<uint32_t>(trials, 2, 128);
        uint64_t bseed = resolve_seed(seed);

        std::vector<double> samples;
        samples.reserve(trials);
        uint32_t phase_hits = 0;
        std::string metric_name, phase_crit;

        if (target == ExperimentTarget::Fold) {
            // Pack ALL M trials x 16 seqs into ONE batched Dual-Grayskull 196-core fold_batch!
            metric_name = "Mean Folding MFE (kcal/mol)";
            phase_crit  = "Pr[MFE < -45 kcal/mol]";
            const uint32_t per_trial = 16;
            std::vector<SequenceRecord> all_seqs;
            all_seqs.reserve(static_cast<size_t>(trials) * per_trial);
            for (uint32_t m = 0; m < trials; ++m) {
                uint64_t tseed = bseed + static_cast<uint64_t>(m) * 0x9E3779B97F4A7C15ULL;
                auto p = generate_prebiotic_pool(per_trial, 48, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, tseed);
                all_seqs.insert(all_seqs.end(), p.begin(), p.end());
            }
            auto folds = fold_batch(all_seqs, temp_k, tel);
            for (uint32_t m = 0; m < trials; ++m) {
                double avg = 0.0;
                for (uint32_t k = 0; k < per_trial; ++k) avg += folds[m * per_trial + k].mfe_kcal;
                avg /= static_cast<double>(per_trial);
                samples.push_back(avg);
                if (avg < -45.0) phase_hits++;
            }
        } else {
            for (uint32_t m = 0; m < trials; ++m) {
                uint64_t tseed = bseed + static_cast<uint64_t>(m) * 0x9E3779B97F4A7C15ULL;
                DualRunTelemetry sub_tel;
                switch (target) {
                    case ExperimentTarget::Quasispecies: {
                        metric_name = "Empirical Error Threshold (mu_crit)";
                        phase_crit  = "Pr[mu_crit >= 0.035]";
                        auto cloud = generate_quasispecies_cloud(64, 40, PolymerKind::RNA, tseed);
                        std::vector<double> mus = {0.0, 0.015, 0.03, 0.045, 0.06, 0.08, 0.11};
                        Rng64 trng(tseed);
                        double sigma = std::clamp(10.0 + 2.0 * trng.normal01(), 4.0, 18.0);
                        auto r = run_quasispecies_sweep(cloud, sigma, 35, mus, &sub_tel);
                        samples.push_back(r.empirical_error_threshold);
                        if (r.empirical_error_threshold >= 0.035) phase_hits++;
                        break;
                    }
                    case ExperimentTarget::Raf: {
                        metric_name = "Maximal RAF Set Size (p=0.10)";
                        phase_crit  = "Pr[Self-Sustaining RAF > 0]";
                        auto pool = generate_prebiotic_pool(64, 36, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, tseed);
                        auto r = run_autocatalytic_sim(pool, 0.10, 35, 0.05f, tseed, &sub_tel);
                        samples.push_back(static_cast<double>(r.max_raf_size));
                        if (r.has_self_sustaining_raf) phase_hits++;
                        break;
                    }
                    case ExperimentTarget::CoopRace: {
                        metric_name = "Cooperative Advantage Ratio (x)";
                        phase_crit  = "Pr[Coop Outcompetes Selfish > 10x]";
                        auto r = run_coop_vs_selfish(16, 16, 80, 0.08f, &sub_tel, tseed, 0.25);
                        samples.push_back(r.coop_advantage_ratio);
                        if (r.coop_advantage_ratio > 10.0) phase_hits++;
                        break;
                    }
                    case ExperimentTarget::Homology: {
                        metric_name = "Homologous Pairs > tau=0.45";
                        phase_crit  = "Pr[Cluster Hits >= 200]";
                        auto pool = generate_prebiotic_pool(128, 48, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, tseed);
                        auto r = run_homology_search(pool, 4, 0.45f, 5, &sub_tel);
                        samples.push_back(static_cast<double>(r.pairs_above_threshold));
                        if (r.pairs_above_threshold >= 200) phase_hits++;
                        break;
                    }
                    case ExperimentTarget::WetDry: {
                        metric_name = "Best Evolved Ribozyme MFE (kcal/mol)";
                        phase_crit  = "Pr[Evolved MFE < -40 kcal/mol]";
                        auto init = generate_prebiotic_pool(24, 32, PrebioticPoolType::RandomUniform, PolymerKind::RNA, tseed);
                        auto r = run_wet_dry_evolution(init, 10, 0.14, 0.16, 0.015, 308.15, 353.15, tseed, &sub_tel);
                        samples.push_back(r.best_mfe_kcal);
                        if (r.best_mfe_kcal < -40.0) phase_hits++;
                        break;
                    }
                    case ExperimentTarget::NeutralNet: {
                        metric_name = "Mutational Robustness (rho)";
                        phase_crit  = "Pr[Robustness rho >= 0.40]";
                        auto focal = generate_prebiotic_pool(1, 36, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, tseed)[0];
                        auto r = run_neutral_network(focal, temp_k, 48, tseed, &sub_tel);
                        samples.push_back(r.mutational_robustness);
                        if (r.mutational_robustness >= 0.40) phase_hits++;
                        break;
                    }
                    default: break;
                }
                if (tel) { tel->items_card0 += sub_tel.items_card0; tel->items_card1 += sub_tel.items_card1; }
            }
        }

        double ms = ms_since(t0);
        snapshot_tel_end(tel);
        if (tel) { tel->mode_name = describe(); tel->total_ms = ms; }
        return summarize_monte_carlo(experiment_target_name(target), metric_name, phase_crit,
                                     samples, phase_hits, bseed, describe(), ms);
    }

    // ========================================================================
    // KERNEL MICROBENCHMARK & SILICON-VS-CPU PARITY SUITE (ALL 4 RISC-V KERNELS)
    // ========================================================================
    std::vector<KernelBenchResult> benchmark_custom_kernels(uint32_t rows = 512, uint32_t cols = 512) {
        std::vector<KernelBenchResult> results;
        if (!ready_) return results;

        rows = align32(rows);
        cols = align32(cols);
        const size_t n = static_cast<size_t>(rows) * cols;
        const int iters = 25;

        Rng64 rng(777);
        std::vector<float> A(n), B(n), C(n), M(n);
        for (size_t i = 0; i < n; ++i) {
            A[i] = static_cast<float>(rng.uniform_u32(4));          // {0,1,2,3}
            B[i] = static_cast<float>(0.05 + 0.90 * rng.uniform01());
            C[i] = static_cast<float>(0.01 + 0.25 * rng.uniform01());
            M[i] = (rng.uniform01() > 0.25) ? 1.0f : 0.0f;
        }

        auto bench_card = [&](CardContext& ctx, const std::string& cname) {
            using namespace tt::tt_metal;
            auto g = ctx.dev->compute_with_storage_grid_size();
            const uint32_t num_tiles = (rows / TILE_SZ) * (cols / TILE_SZ);
            auto [nc, all_c, cg1, cg2, nt1, nt2] = split_work_to_cores(g, num_tiles);

            // 1. bp_boltzmann: exp(A * beta) * M
            {
                const float beta = 1.688f; // 298.15 K
                auto ref = cpu_ref_bp_boltzmann(A, M, beta);
                Tensor dA = upload_tile_f32(ctx.dev, A, rows, cols);
                Tensor dM = upload_tile_f32(ctx.dev, M, rows, cols);
                Tensor dO = alloc_zeros_tile(ctx.dev, rows, cols);

                // Warmup + measure unfused ttnn ops (3 DRAM passes)
                auto run_unfused = [&]() {
                    Tensor s1 = ttnn::multiply(dA, beta, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor s2 = ttnn::exp(s1, false, ttnn::DRAM_MEMORY_CONFIG); s1.deallocate(true);
                    Tensor s3 = ttnn::multiply(s2, dM, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); s2.deallocate(true);
                    s3.deallocate(true);
                };
                run_unfused(); Finish(ctx.dev->command_queue());
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) run_unfused();
                Finish(ctx.dev->command_queue());
                double unf_us = us_since(t0) / iters;

                // Warmup + parity + measure fused RISC-V L1 kernel
                enqueue_bp_boltzmann(ctx, dA, dM, dO, rows, cols, beta);
                Finish(ctx.dev->command_queue());
                auto got = read_tile_f32(dO, rows, cols);

                auto t1 = Clock::now();
                for (int i = 0; i < iters; ++i) enqueue_bp_boltzmann(ctx, dA, dM, dO, rows, cols, beta);
                Finish(ctx.dev->command_queue());
                double fus_us = us_since(t1) / iters;

                dA.deallocate(true); dM.deallocate(true); dO.deallocate(true);
                results.push_back({"bp_boltzmann", cname, rows, cols, nc, ctx.total_cores,
                                   unf_us, fus_us, unf_us / std::max(fus_us, 1e-3),
                                   compute_pcc(ref, got), compute_rmse(ref, got), compute_max_abs_err(ref, got)});
            }

            // 2. quasispecies_step: ReLU(B * inv_f - decay * C)
            {
                const float inv_f = 0.85f, decay = 0.15f;
                auto ref = cpu_ref_quasispecies_step(B, C, inv_f, decay);
                Tensor dQX = upload_tile_f32(ctx.dev, B, rows, cols);
                Tensor dX  = upload_tile_f32(ctx.dev, C, rows, cols);
                Tensor dO  = alloc_zeros_tile(ctx.dev, rows, cols);

                auto run_unfused = [&]() {
                    Tensor s1 = ttnn::multiply(dQX, inv_f, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor s2 = ttnn::multiply(dX, decay, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor s3 = ttnn::subtract(s1, s2, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
                    s1.deallocate(true); s2.deallocate(true);
                    Tensor s4 = ttnn::relu(s3, ttnn::DRAM_MEMORY_CONFIG); s3.deallocate(true);
                    s4.deallocate(true);
                };
                run_unfused(); Finish(ctx.dev->command_queue());
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) run_unfused();
                Finish(ctx.dev->command_queue());
                double unf_us = us_since(t0) / iters;

                enqueue_quasispecies_step(ctx, dQX, dX, dO, rows, cols, inv_f, decay);
                Finish(ctx.dev->command_queue());
                auto got = read_tile_f32(dO, rows, cols);

                auto t1 = Clock::now();
                for (int i = 0; i < iters; ++i) enqueue_quasispecies_step(ctx, dQX, dX, dO, rows, cols, inv_f, decay);
                Finish(ctx.dev->command_queue());
                double fus_us = us_since(t1) / iters;

                dQX.deallocate(true); dX.deallocate(true); dO.deallocate(true);
                results.push_back({"quasispecies_step", cname, rows, cols, nc, ctx.total_cores,
                                   unf_us, fus_us, unf_us / std::max(fus_us, 1e-3),
                                   compute_pcc(ref, got), compute_rmse(ref, got), compute_max_abs_err(ref, got)});
            }

            // 3. autocat_rk_step: ReLU(C*(1-dt*d) + dt*(Phi + J*C))
            {
                const float dt = 0.05f, eff_d = 0.12f;
                auto ref = cpu_ref_autocat_step(B, A, C, dt, eff_d);
                Tensor dC   = upload_tile_f32(ctx.dev, B, rows, cols);
                Tensor dJ   = upload_tile_f32(ctx.dev, A, rows, cols);
                Tensor dPhi = upload_tile_f32(ctx.dev, C, rows, cols);
                Tensor dO   = alloc_zeros_tile(ctx.dev, rows, cols);

                auto run_unfused = [&]() {
                    Tensor jc = ttnn::multiply(dJ, dC, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor rt = ttnn::add(dPhi, jc, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); jc.deallocate(true);
                    Tensor dc = ttnn::multiply(rt, dt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); rt.deallocate(true);
                    Tensor kc = ttnn::multiply(dC, 1.0f - dt * eff_d, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor sm = ttnn::add(kc, dc, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); kc.deallocate(true); dc.deallocate(true);
                    Tensor rl = ttnn::relu(sm, ttnn::DRAM_MEMORY_CONFIG); sm.deallocate(true);
                    rl.deallocate(true);
                };
                run_unfused(); Finish(ctx.dev->command_queue());
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) run_unfused();
                Finish(ctx.dev->command_queue());
                double unf_us = us_since(t0) / iters;

                enqueue_autocat_step(ctx, dC, dJ, dPhi, dO, rows, cols, dt, eff_d);
                Finish(ctx.dev->command_queue());
                auto got = read_tile_f32(dO, rows, cols);

                auto t1 = Clock::now();
                for (int i = 0; i < iters; ++i) enqueue_autocat_step(ctx, dC, dJ, dPhi, dO, rows, cols, dt, eff_d);
                Finish(ctx.dev->command_queue());
                double fus_us = us_since(t1) / iters;

                dC.deallocate(true); dJ.deallocate(true); dPhi.deallocate(true); dO.deallocate(true);
                results.push_back({"autocat_rk_step", cname, rows, cols, nc, ctx.total_cores,
                                   unf_us, fus_us, unf_us / std::max(fus_us, 1e-3),
                                   compute_pcc(ref, got), compute_rmse(ref, got), compute_max_abs_err(ref, got)});
            }

            // 4. homology_filter: (ReLU(S - tau))^2
            {
                const float tau = 0.45f;
                auto ref = cpu_ref_homology_filter(B, tau);
                Tensor dS = upload_tile_f32(ctx.dev, B, rows, cols);
                Tensor dO = alloc_zeros_tile(ctx.dev, rows, cols);

                auto run_unfused = [&]() {
                    Tensor s1 = ttnn::subtract(dS, tau, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    Tensor s2 = ttnn::relu(s1, ttnn::DRAM_MEMORY_CONFIG); s1.deallocate(true);
                    Tensor s3 = ttnn::multiply(s2, s2, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); s2.deallocate(true);
                    s3.deallocate(true);
                };
                run_unfused(); Finish(ctx.dev->command_queue());
                auto t0 = Clock::now();
                for (int i = 0; i < iters; ++i) run_unfused();
                Finish(ctx.dev->command_queue());
                double unf_us = us_since(t0) / iters;

                enqueue_homology_filter(ctx, dS, dO, rows, cols, tau);
                Finish(ctx.dev->command_queue());
                auto got = read_tile_f32(dO, rows, cols);

                auto t1 = Clock::now();
                for (int i = 0; i < iters; ++i) enqueue_homology_filter(ctx, dS, dO, rows, cols, tau);
                Finish(ctx.dev->command_queue());
                double fus_us = us_since(t1) / iters;

                dS.deallocate(true); dO.deallocate(true);
                results.push_back({"homology_filter", cname, rows, cols, nc, ctx.total_cores,
                                   unf_us, fus_us, unf_us / std::max(fus_us, 1e-3),
                                   compute_pcc(ref, got), compute_rmse(ref, got), compute_max_abs_err(ref, got)});
            }
        };

        if (card0_.dev) bench_card(card0_, "Grayskull e150 (dev" + std::to_string(card0_.dev_id) + ")");
        if (dual_card_ && card1_.dev) bench_card(card1_, "Grayskull e75 (dev" + std::to_string(card1_.dev_id) + ")");
        return results;
    }

    void shutdown() {
        card0_.release();
        card1_.release();
        if (card1_.dev) { try { tt::tt_metal::Finish(card1_.dev->command_queue()); } catch (...) {} }
        if (card0_.dev) { try { tt::tt_metal::Finish(card0_.dev->command_queue()); } catch (...) {} }
        if (!dev_map_.empty()) {
            try { tt::tt_metal::detail::CloseDevices(dev_map_); } catch (...) {}
            dev_map_.clear();
        }
        card0_.dev = nullptr; card1_.dev = nullptr;
        dual_card_ = false; ready_ = false;
        release_umd_lock();
    }
};

#endif // TT_METAL_ENABLED

} // namespace abio
