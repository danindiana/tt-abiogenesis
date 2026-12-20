#pragma once
// ============================================================================
// tt-abiogenesis — Portable CPU Reference Engines for All 5 Research Modules
//   1. BP-Fold: Base-Pair Contact Map, Boltzmann Weights & Energy-DP Folding
//   2. Eigen-QS: Quasispecies Replicator Dynamics & Error Catastrophe Solver
//   3. Kauffman-RAF: Autocatalytic Polymer ODE Integrator + Hordijk-Steel RAF
//   4. Kmer-Homology: 3-mer/4-mer Spectral Matrix + Smith-Waterman Verification
//   5. WetDry-Sim: Prebiotic Hydrothermal Wet-Dry Evolutionary Simulator
//
// Every Tensix matrix/kernel stage has an exact CPU reference function here so
// Dual-Grayskull silicon results can be audited with PCC & RMSE verification.
// ============================================================================

#include "abio_types.hpp"
#include "seq_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace abio {

// ============================================================================
// Pure CPU Reference Kernel Primitives (1:1 match with RISC-V Tensix Kernels)
// ============================================================================

// Safe thermal inverse beta = clamp(1 / (R * T), 0.01, 8.0) so exp(3 * beta) never overflows BF16
// Guards against NaN, Inf, zero, or negative Kelvin inputs.
inline float safe_boltzmann_beta(double temperature_k) {
    if (!std::isfinite(temperature_k) || temperature_k <= 0.0) {
        temperature_k = TEMP_AMBIENT_K;
    }
    double T = std::max(temperature_k, 1.0);
    double beta = 1.0 / (GAS_CONST_R * T);
    return static_cast<float>(std::clamp(beta, 0.01, 8.0));
}

// Reference for Kernel #1 (bp_boltzmann):
//   Out[i] = exp(clamp(C[i] * beta_eff, -16, 16)) * M[i]
// Note: In our affinity matrix C >= 0 (0, 1, 2, 3), scaled by beta_eff <= 2.5 (or clamped),
// wait: for T=298K, beta=1/(0.001987*298)=1.688, C*beta <= 5.06, exp(5.06)=158.
// For BF16 accuracy across full dynamic range, we compute exact exp(C * beta_eff) * M.
inline std::vector<float> cpu_ref_bp_boltzmann(
    const std::vector<float>& contact_energy,
    const std::vector<float>& hairpin_mask,
    float beta_eff)
{
    const size_t n = std::min(contact_energy.size(), hairpin_mask.size());
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float x = contact_energy[i] * beta_eff;
        out[i] = std::exp(x) * hairpin_mask[i];
    }
    return out;
}

// Reference for Kernel #2 (quasispecies_step):
//   Out[i] = max(0, qx[i] * inv_mean_f - decay * x_prev[i])
inline std::vector<float> cpu_ref_quasispecies_step(
    const std::vector<float>& qx,
    const std::vector<float>& x_prev,
    float inv_mean_f,
    float decay)
{
    const size_t n = std::min(qx.size(), x_prev.size());
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float v = qx[i] * inv_mean_f - decay * x_prev[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
    return out;
}

// Reference for Kernel #3 (autocat_rk_step):
//   Out[i] = max(0, C[i] + dt * (phi[i] + J[i] * C[i] - eff_decay * C[i]))
//          = max(0, C[i] * (1 - dt * eff_decay) + dt * (phi[i] + J[i] * C[i]))
inline std::vector<float> cpu_ref_autocat_step(
    const std::vector<float>& c_cur,
    const std::vector<float>& flux_j,
    const std::vector<float>& inflow_phi,
    float dt,
    float eff_decay)
{
    const size_t n = std::min({c_cur.size(), flux_j.size(), inflow_phi.size()});
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float dc = inflow_phi[i] + flux_j[i] * c_cur[i] - eff_decay * c_cur[i];
        float v  = c_cur[i] + dt * dc;
        out[i]   = (v > 0.0f) ? v : 0.0f;
    }
    return out;
}

// Reference for Kernel #4 (homology_filter):
//   Out[i] = (max(0, S[i] - tau))^2
inline std::vector<float> cpu_ref_homology_filter(
    const std::vector<float>& sim,
    float tau)
{
    std::vector<float> out(sim.size(), 0.0f);
    for (size_t i = 0; i < sim.size(); ++i) {
        float d = sim[i] - tau;
        if (d > 0.0f) out[i] = d * d;
    }
    return out;
}

// General CPU FP32 dense matrix multiply: C[M x N] = A[M x K] * B[K x N] (or B^T if transpose_b)
inline std::vector<float> cpu_matmul(
    const std::vector<float>& A, uint32_t M, uint32_t K,
    const std::vector<float>& B, uint32_t N, bool transpose_b = false)
{
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
    if (!transpose_b) {
        for (uint32_t i = 0; i < M; ++i) {
            const float* a_row = &A[static_cast<size_t>(i) * K];
            float*       c_row = &C[static_cast<size_t>(i) * N];
            for (uint32_t k = 0; k < K; ++k) {
                float aik = a_row[k];
                if (aik == 0.0f) continue;
                const float* b_row = &B[static_cast<size_t>(k) * N];
                for (uint32_t j = 0; j < N; ++j) {
                    c_row[j] += aik * b_row[j];
                }
            }
        }
    } else {
        // B is [N x K], compute A * B^T
        for (uint32_t i = 0; i < M; ++i) {
            const float* a_row = &A[static_cast<size_t>(i) * K];
            float*       c_row = &C[static_cast<size_t>(i) * N];
            for (uint32_t j = 0; j < N; ++j) {
                const float* b_row = &B[static_cast<size_t>(j) * K];
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += a_row[k] * b_row[k];
                }
                c_row[j] = acc;
            }
        }
    }
    return C;
}

// ============================================================================
// MODULE 1: Base-Pair Contact Map & Thermodynamic Nussinov/Stacking Folding
// ============================================================================

inline FoldingResult fold_sequence_cpu(
    const SequenceRecord& seq,
    double temperature_k = TEMP_AMBIENT_K,
    const std::vector<float>* precomputed_boltzmann = nullptr,
    uint32_t boltzmann_stride = 0)
{
    if (!std::isfinite(temperature_k) || temperature_k <= 0.0) {
        temperature_k = TEMP_AMBIENT_K;
    }
    FoldingResult res;
    res.seq_id = seq.id;
    res.length = static_cast<uint32_t>(seq.bases.size());
    res.temperature_k = temperature_k;

    const uint32_t L = res.length;
    if (L == 0) {
        res.dot_bracket = "";
        return res;
    }
    res.dot_bracket.assign(L, '.');

    // Compute or ingest Boltzmann contact-map statistics
    const float beta = safe_boltzmann_beta(temperature_k);
    double z_sum = 0.0;
    double raw_contact_sum = 0.0;
    uint32_t valid_pairs = 0;

    if (precomputed_boltzmann && boltzmann_stride >= L) {
        for (uint32_t i = 0; i < L; ++i) {
            for (uint32_t j = i + MIN_HAIRPIN_LOOP + 1; j < L; ++j) {
                double bz = (*precomputed_boltzmann)[static_cast<size_t>(i) * boltzmann_stride + j];
                if (std::isfinite(bz)) z_sum += bz;
                float aff = base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind);
                raw_contact_sum += aff;
                valid_pairs++;
            }
        }
    } else {
        for (uint32_t i = 0; i < L; ++i) {
            for (uint32_t j = i + MIN_HAIRPIN_LOOP + 1; j < L; ++j) {
                float aff = base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind);
                z_sum += std::exp(static_cast<double>(aff) * beta);
                raw_contact_sum += aff;
                valid_pairs++;
            }
        }
    }
    res.boltzmann_partition_sum = z_sum;
    res.contact_energy_density = (valid_pairs > 0) ? (raw_contact_sum / valid_pairs) : 0.0;

    // Exact Energy-Weighted Nussinov + Nearest-Neighbor Stacking DP
    // Cap DP length at 512 for fast interactive execution; longer sequences fold first 512 nt window
    const uint32_t N = std::min<uint32_t>(L, 512);
    // Thermal destabilization factor: at higher T (e.g. hydrothermal 360K), pairing weakens smoothly
    const double thermal_scale = std::clamp(1.0 - 0.0045 * (temperature_k - TEMP_AMBIENT_K), 0.25, 1.20);
    const float stack_bonus = static_cast<float>(0.85 * thermal_scale);

    std::vector<float> dp(static_cast<size_t>(N) * N, 0.0f);
    std::vector<int32_t> choice(static_cast<size_t>(N) * N, -1);
    // choice codes: -1=unpaired(i+1,j), -2=unpaired(i,j-1), -3=pair(i,j), >=0=bifurcation k

    for (uint32_t span = MIN_HAIRPIN_LOOP + 1; span < N; ++span) {
        for (uint32_t i = 0; i + span < N; ++i) {
            const uint32_t j = i + span;
            const size_t idx = static_cast<size_t>(i) * N + j;

            float best = dp[static_cast<size_t>(i + 1) * N + j];
            int32_t best_c = -1;

            float v2 = dp[static_cast<size_t>(i) * N + (j - 1)];
            if (v2 > best) {
                best = v2;
                best_c = -2;
            }

            float aff = base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind);
            if (aff > 0.0f) {
                float pair_e = static_cast<float>(aff * thermal_scale);
                // Add nearest-neighbor helical stacking bonus if (i+1, j-1) is also complementary
                if (j >= i + MIN_HAIRPIN_LOOP + 3 &&
                    base_pair_affinity(seq.bases[i + 1], seq.bases[j - 1], seq.kind) > 0.0f) {
                    pair_e += stack_bonus;
                }
                float v3 = dp[static_cast<size_t>(i + 1) * N + (j - 1)] + pair_e;
                if (v3 > best) {
                    best = v3;
                    best_c = -3;
                }
            }

            for (uint32_t k = i + 1; k < j; ++k) {
                float vk = dp[static_cast<size_t>(i) * N + k] + dp[static_cast<size_t>(k + 1) * N + j];
                if (vk > best) {
                    best = vk;
                    best_c = static_cast<int32_t>(k);
                }
            }

            dp[idx] = best;
            choice[idx] = best_c;
        }
    }

    // Iterative traceback (stack-safe, zero recursion overflow risk)
    std::vector<std::pair<uint32_t, uint32_t>> stack;
    stack.reserve(N);
    if (N > 1) stack.push_back({0, N - 1});

    uint32_t num_pairs = 0;
    while (!stack.empty()) {
        auto [i, j] = stack.back();
        stack.pop_back();
        if (i >= j || j - i <= MIN_HAIRPIN_LOOP) continue;
        int32_t c = choice[static_cast<size_t>(i) * N + j];
        if (c == -1) {
            stack.push_back({i + 1, j});
        } else if (c == -2) {
            stack.push_back({i, j - 1});
        } else if (c == -3) {
            res.dot_bracket[i] = '(';
            res.dot_bracket[j] = ')';
            num_pairs++;
            stack.push_back({i + 1, j - 1});
        } else if (c >= 0) {
            uint32_t k = static_cast<uint32_t>(c);
            stack.push_back({k + 1, j});
            stack.push_back({i, k});
        }
    }

    res.paired_bases = 2 * num_pairs;
    res.paired_fraction = (L > 0) ? (static_cast<double>(res.paired_bases) / static_cast<double>(L)) : 0.0;
    res.mfe_kcal = -static_cast<double>(dp[N - 1]); // negative = thermodynamically favorable

    // Count distinct hairpin loops: transitions from '(' to ')' with only '.' in between
    uint32_t loops = 0;
    int last_open = -1;
    for (uint32_t i = 0; i < L; ++i) {
        if (res.dot_bracket[i] == '(') {
            last_open = static_cast<int>(i);
        } else if (res.dot_bracket[i] == ')') {
            if (last_open >= 0) {
                loops++;
                last_open = -1;
            }
        }
    }
    res.stem_loop_count = loops;
    return res;
}

// ============================================================================
// MODULE 2: Eigen Quasispecies & Error Catastrophe Solver (CPU Reference)
// ============================================================================

inline std::vector<float> build_quasispecies_transition_matrix(
    const std::vector<float>& hamming_mat, // [N_pad x N_pad]
    uint32_t N,
    uint32_t N_pad,
    uint32_t seq_len,
    double mutation_rate)
{
    if (!std::isfinite(mutation_rate)) mutation_rate = 0.0;
    const double mu = std::clamp(mutation_rate, 0.0, 0.75);
    std::vector<float> Q(static_cast<size_t>(N_pad) * N_pad, 0.0f);

    for (uint32_t j = 0; j < N; ++j) {
        double col_sum = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double d_raw = std::round(hamming_mat[static_cast<size_t>(i) * N_pad + j]);
            uint32_t d = static_cast<uint32_t>(std::clamp(d_raw, 0.0, static_cast<double>(seq_len)));
            double prob = 0.0;
            if (mu == 0.0) {
                prob = (d == 0) ? 1.0 : 0.0;
            } else if (mu >= 0.75) {
                prob = 1.0 / static_cast<double>(N);
            } else {
                // Exact Jukes-Cantor per-base mutation probability: (1 - mu)^(L - d) * (mu / 3)^d
                double logp = static_cast<double>(seq_len - d) * std::log(1.0 - mu)
                            + static_cast<double>(d) * std::log(mu / 3.0);
                prob = (logp > -60.0) ? std::exp(logp) : 0.0;
            }
            Q[static_cast<size_t>(i) * N_pad + j] = static_cast<float>(prob);
            col_sum += prob;
        }
        // Account for mutation probability mass flowing into the background mutant cloud
        // (off-pool random genotypes are represented by the highest-Hamming cloud indices)
        if (col_sum > 1e-18) {
            double leak = std::max(0.0, 1.0 - col_sum);
            // Distribute any off-cloud leakage proportionally to distant mutant states (i > 0)
            if (leak > 0.0 && N > 1) {
                double per_mutant = leak / static_cast<double>(N - 1);
                for (uint32_t i = 1; i < N; ++i) {
                    Q[static_cast<size_t>(i) * N_pad + j] += static_cast<float>(per_mutant);
                }
                col_sum = 1.0;
            } else {
                float inv = static_cast<float>(1.0 / col_sum);
                for (uint32_t i = 0; i < N; ++i) Q[static_cast<size_t>(i) * N_pad + j] *= inv;
            }
        } else {
            Q[static_cast<size_t>(j) * N_pad + j] = 1.0f;
        }
    }
    return Q;
}

// Build a structured quasispecies genotype cloud around a master proto-ribozyme sequence
inline std::vector<SequenceRecord> generate_quasispecies_cloud(
    uint32_t N,
    uint32_t seq_len,
    PolymerKind kind = PolymerKind::RNA,
    uint64_t seed = 1971)
{
    Rng64 rng(seed);
    std::vector<SequenceRecord> cloud;
    cloud.reserve(N);

    // Master sequence (index 0): stable hairpin proto-ribozyme
    SequenceRecord master;
    master.id = "master_seq";
    master.description = "eigen_master_replicator";
    master.kind = kind;
    master.bases = generate_hairpin_oligomer(rng, seq_len, 0.62);
    cloud.push_back(master);

    // Generate mutants spanning Hamming distances d = 1, 2, 3, ..., L/2
    for (uint32_t i = 1; i < N; ++i) {
        SequenceRecord m = master;
        m.id = "mutant_" + std::to_string(i);
        // Tiered Hamming shells so 1-error, 2-error, ..., deep-cloud mutants are well represented
        uint32_t target_d = 1;
        if (i <= N / 5) target_d = 1;
        else if (i <= (2 * N) / 5) target_d = 2;
        else if (i <= (3 * N) / 5) target_d = std::min<uint32_t>(seq_len, 4);
        else if (i <= (4 * N) / 5) target_d = std::min<uint32_t>(seq_len, std::max<uint32_t>(6, seq_len / 5));
        else target_d = std::min<uint32_t>(seq_len, std::max<uint32_t>(8, seq_len / 2));

        m.description = "hamming_shell_" + std::to_string(target_d);
        std::vector<uint32_t> pos(seq_len);
        std::iota(pos.begin(), pos.end(), 0);
        for (uint32_t k = 0; k < target_d && k < seq_len; ++k) {
            uint32_t swap_idx = k + rng.uniform_u32(seq_len - k);
            std::swap(pos[k], pos[swap_idx]);
            uint32_t p = pos[k];
            m.bases[p] = static_cast<uint8_t>((m.bases[p] + 1 + rng.uniform_u32(3)) & 3u);
        }
        cloud.push_back(std::move(m));
    }
    return cloud;
}

inline QuasispeciesSweepResult run_quasispecies_sweep_cpu(
    const std::vector<SequenceRecord>& cloud,
    double master_superiority = 10.0,
    uint32_t generations = 80,
    const std::vector<double>& mu_grid = {})
{
    auto t0 = std::chrono::steady_clock::now();
    QuasispeciesSweepResult res;
    res.backend_name = "cpu_fp32";
    if (cloud.empty()) return res;

    const uint32_t N = static_cast<uint32_t>(cloud.size());
    const uint32_t L = static_cast<uint32_t>(cloud[0].bases.size());
    res.num_genotypes = N;
    res.seq_length = L;
    res.master_superiority_sigma = master_superiority;
    res.theoretical_error_threshold = (L > 0 && master_superiority > 1.0)
        ? (std::log(master_superiority) / static_cast<double>(L))
        : 0.0;

    // Step 1: Pairwise Hamming distance matrix via one-hot matmul: D = L - S * S^T
    uint32_t N_pad = 0, D_pad = 0;
    auto S = encode_batch_onehot_flat(cloud, L, N_pad, D_pad);
    auto matches = cpu_matmul(S, N_pad, D_pad, S, N_pad, true);
    std::vector<float> hamming(static_cast<size_t>(N_pad) * N_pad, 0.0f);
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            if (i == j) {
                hamming[static_cast<size_t>(i) * N_pad + j] = 0.0f;
            } else {
                float m = matches[static_cast<size_t>(i) * N_pad + j];
                hamming[static_cast<size_t>(i) * N_pad + j] = std::max(0.0f, static_cast<float>(L) - m);
            }
        }
    }

    // Fitness vector: Eigen sharp-peak + subtle folding stability modulation
    std::vector<float> fitness(N, 1.0f);
    fitness[0] = static_cast<float>(master_superiority);
    for (uint32_t i = 1; i < N; ++i) {
        double gc = cloud[i].gc_content();
        fitness[i] = static_cast<float>(1.0 + 0.08 * (1.0 - std::abs(gc - 0.55)));
    }

    std::vector<double> mus = mu_grid;
    if (mus.empty()) {
        double mu_max = std::min(0.35, std::max(0.08, 3.0 * res.theoretical_error_threshold));
        for (int k = 0; k <= 16; ++k) {
            mus.push_back(mu_max * static_cast<double>(k) / 16.0);
        }
    }

    bool found_crit = false;
    res.empirical_error_threshold = mus.back();

    for (double mu : mus) {
        auto Q = build_quasispecies_transition_matrix(hamming, N, N_pad, L, mu);
        // Pre-multiply Q_f[i, j] = Q[i, j] * fitness[j]
        std::vector<float> Qf(static_cast<size_t>(N_pad) * N_pad, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                Qf[static_cast<size_t>(i) * N_pad + j] = Q[static_cast<size_t>(i) * N_pad + j] * fitness[j];
            }
        }

        // Initial population: 50% master, 50% uniform across mutants
        std::vector<float> x(N_pad, 0.0f);
        x[0] = 0.5f;
        if (N > 1) {
            float rem = 0.5f / static_cast<float>(N - 1);
            for (uint32_t i = 1; i < N; ++i) x[i] = rem;
        } else {
            x[0] = 1.0f;
        }

        double mean_f = 1.0;
        for (uint32_t g = 0; g < generations; ++g) {
            // Compute qx = Qf * x (matrix-vector)
            std::vector<float> qx(N_pad, 0.0f);
            for (uint32_t i = 0; i < N; ++i) {
                double acc = 0.0;
                const float* row = &Qf[static_cast<size_t>(i) * N_pad];
                for (uint32_t j = 0; j < N; ++j) acc += static_cast<double>(row[j]) * x[j];
                qx[i] = static_cast<float>(acc);
            }

            mean_f = 0.0;
            for (uint32_t i = 0; i < N; ++i) mean_f += static_cast<double>(qx[i]);
            float inv_mean_f = (mean_f > 1e-12) ? static_cast<float>(1.0 / mean_f) : 1.0f;
            x = cpu_ref_quasispecies_step(qx, x, inv_mean_f, 0.0f);

            // Re-normalize defensively
            double sum_x = 0.0;
            for (uint32_t i = 0; i < N; ++i) sum_x += x[i];
            if (sum_x > 1e-12) {
                float inv = static_cast<float>(1.0 / sum_x);
                for (uint32_t i = 0; i < N; ++i) x[i] *= inv;
            }
        }

        QuasispeciesPoint pt;
        pt.mutation_rate = mu;
        pt.master_fraction = x[0];
        pt.mean_fitness = mean_f;
        pt.generations_run = generations;

        double ent = 0.0;
        double mean_hd = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            if (x[i] > 1e-12f) ent -= static_cast<double>(x[i]) * std::log2(static_cast<double>(x[i]));
            mean_hd += static_cast<double>(x[i]) * hamming[static_cast<size_t>(i) * N_pad + 0];
        }
        pt.shannon_diversity = ent;
        pt.mean_hamming_from_master = mean_hd;
        // Error catastrophe: master fraction drops below 5% (or close to uniform 1/N)
        pt.error_catastrophe = (pt.master_fraction < std::max(0.05, 3.0 / static_cast<double>(N)));
        if (!found_crit && pt.error_catastrophe) {
            found_crit = true;
            res.empirical_error_threshold = mu;
        }
        res.curve.push_back(pt);
    }

    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// MODULE 3: Kauffman RAF Autocatalytic Chemical Reaction Network (CPU Ref)
// ============================================================================

struct Reaction {
    uint32_t reactant_a = 0;
    uint32_t reactant_b = 0;
    uint32_t product    = 0;
    std::vector<uint32_t> catalysts;
};

// Exact Hordijk-Steel Maximal RAF Set Algorithm
inline uint32_t compute_maximal_raf_size(
    uint32_t num_species,
    uint32_t num_food,
    const std::vector<Reaction>& reactions)
{
    std::vector<bool> active_r(reactions.size(), true);

    bool changed = true;
    while (changed) {
        changed = false;

        // 1. Compute food-generated closure F* under currently active reactions
        std::vector<bool> available(num_species, false);
        for (uint32_t i = 0; i < std::min(num_food, num_species); ++i) available[i] = true;

        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t r = 0; r < reactions.size(); ++r) {
                if (!active_r[r]) continue;
                const auto& rx = reactions[r];
                if (available[rx.reactant_a] && available[rx.reactant_b] && !available[rx.product]) {
                    available[rx.product] = true;
                    grew = true;
                }
            }
        }

        // 2. Prune reactions whose reactants aren't in F* OR that lack a catalyst in F*
        for (size_t r = 0; r < reactions.size(); ++r) {
            if (!active_r[r]) continue;
            const auto& rx = reactions[r];
            bool react_ok = available[rx.reactant_a] && available[rx.reactant_b];
            bool cat_ok = false;
            for (uint32_t c : rx.catalysts) {
                if (c < num_species && available[c]) {
                    cat_ok = true;
                    break;
                }
            }
            if (!react_ok || !cat_ok) {
                active_r[r] = false;
                changed = true;
            }
        }
    }

    uint32_t count = 0;
    for (bool a : active_r) if (a) ++count;
    return count;
}

// Build catalysis matrix K[N_pad x N_pad] from sequence template complementarity
inline void build_autocatalytic_network(
    const std::vector<SequenceRecord>& pool,
    double catalysis_density,
    uint32_t num_food,
    uint64_t seed,
    std::vector<float>& K_mat,
    uint32_t& N_pad,
    std::vector<Reaction>& reactions)
{
    Rng64 rng(seed);
    const uint32_t N = static_cast<uint32_t>(pool.size());
    N_pad = align32(N);
    K_mat.assign(static_cast<size_t>(N_pad) * N_pad, 0.0f);
    reactions.clear();

    // Compute 3-mer spectrum of forward & reverse-complement sequences to score template complementarity
    uint32_t dummy_np = 0, D = 0;
    auto fwd = encode_kmer_spectrum_matrix(pool, 3, dummy_np, D);
    std::vector<SequenceRecord> rc_pool = pool;
    for (auto& r : rc_pool) r.bases = reverse_complement(r.bases);
    auto rev = encode_kmer_spectrum_matrix(rc_pool, 3, dummy_np, D);

    // Complementarity score matrix Comp[i, j] = fwd[i] . rev[j] (template-binding affinity!)
    auto comp = cpu_matmul(fwd, N_pad, D, rev, N_pad, true);

    // Threshold so roughly `catalysis_density` fraction of pairs are active catalytic links
    std::vector<float> scores;
    scores.reserve(static_cast<size_t>(N) * N);
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            if (i != j) scores.push_back(comp[static_cast<size_t>(i) * N_pad + j]);
        }
    }
    float thresh = 0.5f;
    if (!scores.empty()) {
        double p = std::clamp(catalysis_density, 0.0, 1.0);
        size_t idx = static_cast<size_t>((1.0 - p) * static_cast<double>(scores.size() - 1));
        std::nth_element(scores.begin(), scores.begin() + idx, scores.end());
        thresh = scores[idx];
    }

    // Populate catalysis rate matrix K and discrete ligation reaction graph for Hordijk-Steel RAF check
    // Physically faithful per-link k_cat (independent of density p) so crossing percolation p_c drives
    // nonlinear autocatalytic biomass amplification!
    const double scale = 2.4 / std::max(1.0, static_cast<double>(N));
    for (uint32_t prod = num_food; prod < N; ++prod) {
        Reaction rx;
        // Ligation of two shorter/earlier oligomers (biased toward food/lower indices)
        rx.reactant_a = rng.uniform_u32(std::max<uint32_t>(1, std::min(prod, num_food + prod / 2)));
        rx.reactant_b = rng.uniform_u32(std::max<uint32_t>(1, prod));
        rx.product    = prod;
        for (uint32_t cat = 0; cat < N; ++cat) {
            if (cat == prod) continue;
            float s = comp[static_cast<size_t>(prod) * N_pad + cat];
            if (s >= thresh && catalysis_density > 0.0) {
                K_mat[static_cast<size_t>(prod) * N_pad + cat] = static_cast<float>(s * scale);
                rx.catalysts.push_back(cat);
            }
        }
        reactions.push_back(std::move(rx));
    }
}

inline AutocatalyticResult run_autocatalytic_sim_cpu(
    const std::vector<SequenceRecord>& pool,
    double catalysis_density = 0.08,
    uint32_t steps = 120,
    float dt = 0.05f,
    uint64_t seed = 1986)
{
    auto t0 = std::chrono::steady_clock::now();
    AutocatalyticResult res;
    res.backend_name = "cpu_fp32";
    const uint32_t N = static_cast<uint32_t>(pool.size());
    if (N == 0) return res;

    if (!std::isfinite(catalysis_density)) catalysis_density = 0.0;
    catalysis_density = std::clamp(catalysis_density, 0.0, 1.0);
    if (!std::isfinite(dt) || dt <= 0.0f) dt = 0.05f;
    dt = std::clamp(dt, 0.001f, 1.0f);
    const uint32_t num_food = std::max<uint32_t>(4, N / 8);
    res.num_species = N;
    res.num_food = num_food;
    res.catalysis_density = catalysis_density;

    std::vector<float> K_mat;
    uint32_t N_pad = 0;
    std::vector<Reaction> reactions;
    build_autocatalytic_network(pool, catalysis_density, num_food, seed, K_mat, N_pad, reactions);

    // Exact Hordijk-Steel Maximal RAF closure
    res.max_raf_size = compute_maximal_raf_size(N, num_food, reactions);
    res.has_self_sustaining_raf = (res.max_raf_size > 0);

    // Spectral radius proxy via max row sum of K
    double max_row = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double rs = 0.0;
        for (uint32_t j = 0; j < N; ++j) rs += K_mat[static_cast<size_t>(i) * N_pad + j];
        max_row = std::max(max_row, rs);
    }
    res.spectral_radius_proxy = max_row;

    // Initial concentrations: food abundant, polymers trace
    std::vector<float> c(N_pad, 0.0f);
    std::vector<float> phi(N_pad, 0.0f);
    double init_biomass = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        if (i < num_food) {
            c[i]   = 0.30f;
            phi[i] = 0.08f; // hydrothermal food influx
        } else {
            c[i]   = 0.04f;
            phi[i] = 0.004f;
        }
        init_biomass += c[i];
    }

    const float base_decay = 0.05f;
    const float carrying_gamma = 0.015f;

    res.biomass_trajectory.reserve(steps + 1);
    res.diversity_trajectory.reserve(steps + 1);

    auto record_state = [&]() {
        double tot = 0.0;
        for (uint32_t i = 0; i < N; ++i) tot += c[i];
        double ent = 0.0;
        if (tot > 1e-12) {
            for (uint32_t i = 0; i < N; ++i) {
                if (c[i] > 1e-12f) {
                    double p = static_cast<double>(c[i]) / tot;
                    ent -= p * std::log2(p);
                }
            }
        }
        res.biomass_trajectory.push_back(tot);
        res.diversity_trajectory.push_back(ent);
    };

    record_state();
    for (uint32_t s = 0; s < steps; ++s) {
        // Compute catalytic flux J = K * c
        std::vector<float> J(N_pad, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            double acc = 0.0;
            const float* row = &K_mat[static_cast<size_t>(i) * N_pad];
            for (uint32_t j = 0; j < N; ++j) acc += static_cast<double>(row[j]) * c[j];
            J[i] = static_cast<float>(acc);
        }

        double tot = 0.0;
        for (uint32_t i = 0; i < N; ++i) tot += c[i];
        float eff_decay = base_decay + carrying_gamma * static_cast<float>(tot);

        c = cpu_ref_autocat_step(c, J, phi, dt, eff_decay);
        record_state();
    }

    res.final_total_biomass = res.biomass_trajectory.back();
    res.autocatalytic_amplification = (init_biomass > 1e-12) ? (res.final_total_biomass / init_biomass) : 0.0;
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// MODULE 4: k-mer Spectral Homology Matrix + Smith-Waterman Verification
// ============================================================================

struct SWResult {
    int32_t  score = 0;
    uint32_t align_len = 0;
    double   identity = 0.0;
};

// Exact Smith-Waterman local sequence alignment (match=+2, mismatch=-1, gap=-2)
inline SWResult smith_waterman_local(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    SWResult res;
    const size_t n = std::min<size_t>(a.size(), 512);
    const size_t m = std::min<size_t>(b.size(), 512);
    if (n == 0 || m == 0) return res;

    std::vector<int32_t> H((n + 1) * (m + 1), 0);
    std::vector<uint8_t> trace((n + 1) * (m + 1), 0); // 0=stop, 1=diag, 2=up, 3=left

    int32_t best_score = 0;
    size_t best_i = 0, best_j = 0;

    for (size_t i = 1; i <= n; ++i) {
        for (size_t j = 1; j <= m; ++j) {
            int32_t sub  = (a[i - 1] == b[j - 1]) ? 2 : -1;
            int32_t diag = H[(i - 1) * (m + 1) + (j - 1)] + sub;
            int32_t up   = H[(i - 1) * (m + 1) + j] - 2;
            int32_t left = H[i * (m + 1) + (j - 1)] - 2;

            int32_t v = 0;
            uint8_t tr = 0;
            if (diag > v) { v = diag; tr = 1; }
            if (up   > v) { v = up;   tr = 2; }
            if (left > v) { v = left; tr = 3; }

            H[i * (m + 1) + j] = v;
            trace[i * (m + 1) + j] = tr;
            if (v > best_score) {
                best_score = v;
                best_i = i;
                best_j = j;
            }
        }
    }

    res.score = best_score;
    uint32_t alen = 0, matches = 0;
    size_t i = best_i, j = best_j;
    while (i > 0 && j > 0) {
        uint8_t tr = trace[i * (m + 1) + j];
        if (tr == 0) break;
        if (tr == 1) {
            if (a[i - 1] == b[j - 1]) matches++;
            alen++;
            i--; j--;
        } else if (tr == 2) {
            alen++;
            i--;
        } else {
            alen++;
            j--;
        }
    }
    res.align_len = alen;
    res.identity = (alen > 0) ? (static_cast<double>(matches) / static_cast<double>(alen)) : 0.0;
    return res;
}

inline bool contains_motif(const std::vector<uint8_t>& seq, const std::vector<uint8_t>& motif) {
    if (motif.empty() || seq.size() < motif.size()) return false;
    auto it = std::search(seq.begin(), seq.end(), motif.begin(), motif.end());
    return it != seq.end();
}

inline HomologySearchResult finalize_homology_from_matrix(
    const std::vector<SequenceRecord>& seqs,
    const std::vector<float>& sim_matrix, // [N_pad x N_pad] raw or filtered
    const std::vector<float>& filtered_matrix, // [N_pad x N_pad] ReLU(S - tau)^2
    uint32_t N_pad,
    uint32_t k,
    float tau,
    uint32_t top_k,
    const std::string& backend_name,
    double compute_ms)
{
    HomologySearchResult res;
    const uint32_t N = static_cast<uint32_t>(seqs.size());
    res.num_sequences = N;
    res.kmer_k = k;
    res.backend_name = backend_name;
    res.compute_ms = compute_ms;

    static const std::vector<uint8_t> kHammerheadCore = {1, 3, 2, 0, 3, 2, 0};     // CUGAUGA
    static const std::vector<uint8_t> kTRNATLoop      = {2, 3, 3, 1, 2, 0, 0};     // GUUCGAA
    static const std::vector<uint8_t> kPolyPurine     = {2, 0, 2, 0, 2, 0, 0, 2};  // GAGAGAAG

    for (const auto& s : seqs) {
        if (contains_motif(s.bases, kHammerheadCore)) res.motif_hits_hammerhead++;
        if (contains_motif(s.bases, kTRNATLoop))      res.motif_hits_trna_tloop++;
        if (contains_motif(s.bases, kPolyPurine))     res.motif_hits_polypurine++;
    }

    // Min-heap for top-K homologous pairs
    using PairEntry = std::pair<float, std::pair<uint32_t, uint32_t>>;
    auto cmp = [](const PairEntry& a, const PairEntry& b) { return a.first > b.first; };
    std::priority_queue<PairEntry, std::vector<PairEntry>, decltype(cmp)> pq(cmp);

    double sum_sim = 0.0;
    uint64_t total_pairs = 0;
    uint64_t above_tau = 0;

    for (uint32_t i = 0; i < N; ++i) {
        const float* s_row = &sim_matrix[static_cast<size_t>(i) * N_pad];
        const float* f_row = &filtered_matrix[static_cast<size_t>(i) * N_pad];
        for (uint32_t j = i + 1; j < N; ++j) {
            float s = s_row[j];
            sum_sim += s;
            total_pairs++;
            if (f_row[j] > 0.0f || s > tau) {
                above_tau++;
                if (pq.size() < top_k) {
                    pq.push({s, {i, j}});
                } else if (s > pq.top().first) {
                    pq.pop();
                    pq.push({s, {i, j}});
                }
            }
        }
    }

    res.total_pairs_evaluated = static_cast<uint32_t>(std::min<uint64_t>(total_pairs, UINT32_MAX));
    res.pairs_above_threshold = static_cast<uint32_t>(std::min<uint64_t>(above_tau, UINT32_MAX));
    res.mean_pairwise_similarity = (total_pairs > 0) ? (sum_sim / static_cast<double>(total_pairs)) : 0.0;

    std::vector<PairEntry> best;
    while (!pq.empty()) { best.push_back(pq.top()); pq.pop(); }
    std::sort(best.begin(), best.end(), [](const PairEntry& a, const PairEntry& b) {
        return a.first > b.first;
    });

    for (const auto& e : best) {
        HomologyHit h;
        h.seq_a = e.second.first;
        h.seq_b = e.second.second;
        h.id_a  = seqs[h.seq_a].id;
        h.id_b  = seqs[h.seq_b].id;
        h.kmer_cosine = e.first;
        auto sw = smith_waterman_local(seqs[h.seq_a].bases, seqs[h.seq_b].bases);
        h.sw_score = sw.score;
        h.sw_align_len = sw.align_len;
        h.sw_identity = sw.identity;
        res.top_hits.push_back(std::move(h));
    }
    return res;
}

// Fast single-buffer finalizer: reconstructs S_ij = tau + sqrt(F_ij) strictly from
// the fused RISC-V Kernel #4 output F = (ReLU(S - tau))^2, halving PCIe D2H traffic!
inline HomologySearchResult finalize_homology_from_filtered(
    const std::vector<SequenceRecord>& seqs,
    const std::vector<float>& filtered_matrix,
    uint32_t N_pad,
    uint32_t k,
    float tau,
    uint32_t top_k,
    const std::string& backend_name,
    double compute_ms)
{
    HomologySearchResult res;
    const uint32_t N = static_cast<uint32_t>(seqs.size());
    res.num_sequences = N;
    res.kmer_k = k;
    res.backend_name = backend_name;
    res.compute_ms = compute_ms;

    static const std::vector<uint8_t> kHammerheadCore = {1, 3, 2, 0, 3, 2, 0};
    static const std::vector<uint8_t> kTRNATLoop      = {2, 3, 3, 1, 2, 0, 0};
    static const std::vector<uint8_t> kPolyPurine     = {2, 0, 2, 0, 2, 0, 0, 2};

    for (const auto& s : seqs) {
        if (contains_motif(s.bases, kHammerheadCore)) res.motif_hits_hammerhead++;
        if (contains_motif(s.bases, kTRNATLoop))      res.motif_hits_trna_tloop++;
        if (contains_motif(s.bases, kPolyPurine))     res.motif_hits_polypurine++;
    }

    using PairEntry = std::pair<float, std::pair<uint32_t, uint32_t>>;
    auto cmp = [](const PairEntry& a, const PairEntry& b) { return a.first > b.first; };
    std::priority_queue<PairEntry, std::vector<PairEntry>, decltype(cmp)> pq(cmp);

    double sum_above = 0.0;
    uint64_t total_pairs = 0;
    uint64_t above_tau = 0;

    for (uint32_t i = 0; i < N; ++i) {
        const float* f_row = &filtered_matrix[static_cast<size_t>(i) * N_pad];
        for (uint32_t j = i + 1; j < N; ++j) {
            total_pairs++;
            float fv = f_row[j];
            if (fv > 1e-8f) {
                float s = std::min(1.0f, tau + std::sqrt(fv));
                sum_above += s;
                above_tau++;
                if (pq.size() < top_k) {
                    pq.push({s, {i, j}});
                } else if (s > pq.top().first) {
                    pq.pop();
                    pq.push({s, {i, j}});
                }
            }
        }
    }

    res.total_pairs_evaluated = static_cast<uint32_t>(std::min<uint64_t>(total_pairs, UINT32_MAX));
    res.pairs_above_threshold = static_cast<uint32_t>(std::min<uint64_t>(above_tau, UINT32_MAX));
    res.mean_pairwise_similarity = (above_tau > 0) ? (sum_above / static_cast<double>(above_tau)) : 0.0;

    std::vector<PairEntry> best;
    while (!pq.empty()) { best.push_back(pq.top()); pq.pop(); }
    std::sort(best.begin(), best.end(), [](const PairEntry& a, const PairEntry& b) {
        return a.first > b.first;
    });

    for (const auto& e : best) {
        HomologyHit h;
        h.seq_a = e.second.first;
        h.seq_b = e.second.second;
        h.id_a  = seqs[h.seq_a].id;
        h.id_b  = seqs[h.seq_b].id;
        h.kmer_cosine = e.first;
        auto sw = smith_waterman_local(seqs[h.seq_a].bases, seqs[h.seq_b].bases);
        h.sw_score = sw.score;
        h.sw_align_len = sw.align_len;
        h.sw_identity = sw.identity;
        res.top_hits.push_back(std::move(h));
    }
    return res;
}

inline HomologySearchResult run_homology_search_cpu(
    const std::vector<SequenceRecord>& seqs,
    uint32_t k = 3,
    float tau = 0.55f,
    uint32_t top_k = 15)
{
    auto t0 = std::chrono::steady_clock::now();
    if (seqs.empty()) return HomologySearchResult{};

    uint32_t N_pad = 0, D = 0;
    auto X = encode_kmer_spectrum_matrix(seqs, k, N_pad, D);
    auto S = cpu_matmul(X, N_pad, D, X, N_pad, true);
    auto F = cpu_ref_homology_filter(S, tau);

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return finalize_homology_from_matrix(seqs, S, F, N_pad, k, tau, top_k, "cpu_fp32", ms);
}

// ============================================================================
// MODULE 5: Prebiotic Wet-Dry Thermal Cycling Evolution Simulator (CPU Ref)
// ============================================================================

inline WetDryEvolutionResult run_wet_dry_evolution_cpu(
    std::vector<SequenceRecord> pop,
    uint32_t cycles = 40,
    double hydrolysis_rate = 0.14,
    double ligation_rate = 0.12,
    double mutation_rate = 0.015,
    double wet_temp_k = 308.15,
    double dry_temp_k = 353.15,
    uint64_t seed = 2026)
{
    auto t0 = std::chrono::steady_clock::now();
    WetDryEvolutionResult res;
    res.backend_name = "cpu_fp32";
    res.population_size = static_cast<uint32_t>(pop.size());
    res.total_cycles = cycles;
    if (!std::isfinite(hydrolysis_rate)) hydrolysis_rate = 0.14;
    if (!std::isfinite(ligation_rate))   ligation_rate   = 0.12;
    if (!std::isfinite(mutation_rate))   mutation_rate   = 0.015;
    if (!std::isfinite(wet_temp_k) || wet_temp_k <= 0.0) wet_temp_k = 308.15;
    if (!std::isfinite(dry_temp_k) || dry_temp_k <= 0.0) dry_temp_k = 353.15;
    hydrolysis_rate = std::clamp(hydrolysis_rate, 0.0, 1.0);
    ligation_rate   = std::clamp(ligation_rate, 0.0, 1.0);
    mutation_rate   = std::clamp(mutation_rate, 0.0, 0.75);
    res.hydrolysis_rate = hydrolysis_rate;
    res.ligation_rate = ligation_rate;
    res.mutation_rate = mutation_rate;
    res.wet_temp_k = wet_temp_k;
    res.dry_temp_k = dry_temp_k;
    if (pop.empty() || cycles == 0) return res;

    Rng64 rng(seed);
    static const std::vector<uint8_t> kTargetMotif = {1, 3, 2, 0, 3, 2, 0}; // CUGAUGA proto-catalytic motif
    const uint32_t N = static_cast<uint32_t>(pop.size());
    const uint32_t max_len = 96;
    const uint32_t min_len = 16;

    double global_best_mfe = 1e9;
    std::string global_best_id, global_best_seq, global_best_db;

    for (uint32_t cyc = 0; cyc < cycles; ++cyc) {
        const bool is_dry = (cyc % 2 == 1);
        const double T = is_dry ? dry_temp_k : wet_temp_k;

        std::vector<double> fitness(N, 0.0);
        double sum_len = 0.0, sum_gc = 0.0, sum_mfe = 0.0, sum_pf = 0.0, sum_fit = 0.0;
        uint32_t ribo_cands = 0;
        uint32_t motif_hits = 0;
        std::unordered_map<std::string, uint32_t> seq_counts;

        for (uint32_t i = 0; i < N; ++i) {
            auto fr = fold_sequence_cpu(pop[i], T);
            double gc = pop[i].gc_content();
            bool has_m = contains_motif(pop[i].bases, kTargetMotif);
            if (has_m) motif_hits++;

            // Biophysical survival fitness:
            //   1. Thermodynamic folding stability (-MFE / L) protects against wet hydrolysis
            //   2. Moderate-high GC stabilizes stems against dry heat
            //   3. Catalytic motif provides templating replication boost
            double stab_per_nt = (pop[i].length() > 0) ? (-fr.mfe_kcal / static_cast<double>(pop[i].length())) : 0.0;
            double gc_term = std::exp(-4.0 * (gc - 0.62) * (gc - 0.62));
            double motif_bonus = has_m ? 1.45 : 1.0;
            double f = (0.35 + 1.8 * stab_per_nt + 0.6 * fr.paired_fraction) * gc_term * motif_bonus;
            fitness[i] = std::max(0.05, f);

            sum_len += static_cast<double>(pop[i].length());
            sum_gc  += gc;
            sum_mfe += fr.mfe_kcal;
            sum_pf  += fr.paired_fraction;
            sum_fit += fitness[i];
            if (fr.paired_fraction >= 0.45 && fr.stem_loop_count >= 1) ribo_cands++;

            if (fr.mfe_kcal < global_best_mfe) {
                global_best_mfe = fr.mfe_kcal;
                global_best_id  = pop[i].id;
                global_best_seq = pop[i].to_string();
                global_best_db  = fr.dot_bracket;
            }
            seq_counts[pop[i].to_string()]++;
        }

        double pop_ent = 0.0;
        for (const auto& [k_seq, cnt] : seq_counts) {
            double p = static_cast<double>(cnt) / static_cast<double>(N);
            pop_ent -= p * std::log2(p);
        }

        WetDryCycleSnapshot snap;
        snap.cycle = cyc;
        snap.temperature_k = T;
        snap.mean_length = sum_len / N;
        snap.mean_gc = sum_gc / N;
        snap.mean_mfe_kcal = sum_mfe / N;
        snap.mean_paired_frac = sum_pf / N;
        snap.pop_entropy_bits = pop_ent;
        snap.top_motif_fraction = static_cast<double>(motif_hits) / N;
        snap.mean_fitness = sum_fit / N;
        snap.folded_ribozyme_candidates = ribo_cands;
        res.history.push_back(snap);

        // Evolutionary update: Fitness-proportionate selection + Wet Hydrolysis / Dry Ligation + Mutation
        std::vector<double> cdf(N, 0.0);
        double run = 0.0;
        for (uint32_t i = 0; i < N; ++i) { run += fitness[i]; cdf[i] = run; }

        std::vector<SequenceRecord> next_pop;
        next_pop.reserve(N);

        // Preserve top elite sequence (elitism = 1)
        uint32_t elite_idx = static_cast<uint32_t>(std::max_element(fitness.begin(), fitness.end()) - fitness.begin());
        next_pop.push_back(pop[elite_idx]);

        for (uint32_t i = 1; i < N; ++i) {
            double u = rng.uniform01() * run;
            auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
            uint32_t parent_idx = static_cast<uint32_t>(std::min<size_t>(it - cdf.begin(), N - 1));
            SequenceRecord child = pop[parent_idx];
            child.id = "c" + std::to_string(cyc + 1) + "_s" + std::to_string(i);

            if (!is_dry) {
                // Wet phase: hydrolysis cleaves ends of less-stable oligomers
                if (rng.uniform01() < hydrolysis_rate && child.bases.size() > min_len) {
                    uint32_t cut = 1 + rng.uniform_u32(std::min<uint32_t>(4, static_cast<uint32_t>(child.bases.size() - min_len)));
                    if (rng.next_u64() & 1) child.bases.erase(child.bases.begin(), child.bases.begin() + cut);
                    else child.bases.resize(child.bases.size() - cut);
                }
            } else {
                // Dry phase: dehydration condensation ligates short oligomers or appends monomers
                if (rng.uniform01() < ligation_rate && child.bases.size() < max_len) {
                    uint32_t donor_idx = rng.uniform_u32(N);
                    const auto& donor = pop[donor_idx].bases;
                    uint32_t frag = std::min<uint32_t>(
                        static_cast<uint32_t>(max_len - child.bases.size()),
                        std::min<uint32_t>(6, static_cast<uint32_t>(donor.size())));
                    if (frag > 0) {
                        uint32_t off = rng.uniform_u32(static_cast<uint32_t>(donor.size() - frag + 1));
                        child.bases.insert(child.bases.end(), donor.begin() + off, donor.begin() + off + frag);
                    }
                }
            }

            // Point copying mutations
            for (uint8_t& b : child.bases) {
                if (rng.uniform01() < mutation_rate) {
                    b = static_cast<uint8_t>((b + 1 + rng.uniform_u32(3)) & 3u);
                }
            }
            next_pop.push_back(std::move(child));
        }
        pop = std::move(next_pop);
    }

    res.best_sequence_id = global_best_id;
    res.best_sequence    = global_best_seq;
    res.best_dot_bracket = global_best_db;
    res.best_mfe_kcal    = global_best_mfe;
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace abio
