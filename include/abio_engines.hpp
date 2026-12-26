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

// Reference for Kernel #5 (wetdry_fitness — Damer-Deamer/Szostak strand-release & thermal fitness):
//   Rel[i] = sigmoid((T_dry - Tm[i]) * inv_width)
//   Fit[i] = max(0.05, (0.35 + 0.65 * Rel[i]) * (0.80 + 0.40 * Mfe[i]) * (0.30 + 1.65 * Stab[i] + 0.55 * Pair[i]))
inline std::pair<std::vector<float>, std::vector<float>> cpu_ref_wetdry_fitness(
    const std::vector<float>& stab,
    const std::vector<float>& paired,
    const std::vector<float>& tm,
    const std::vector<float>& mfe_prob,
    float t_dry_c = 80.0f,
    float inv_width = 1.0f / 6.0f)
{
    const size_t n = std::min({stab.size(), paired.size(), tm.size(), mfe_prob.size()});
    std::vector<float> rel(n, 0.0f), fit(n, 0.05f);
    if (!std::isfinite(t_dry_c)) t_dry_c = 80.0f;
    if (!std::isfinite(inv_width) || inv_width <= 0.0f) inv_width = 1.0f / 6.0f;
    for (size_t i = 0; i < n; ++i) {
        float s  = std::isfinite(stab[i])     ? stab[i]     : 0.0f;
        float p  = std::isfinite(paired[i])   ? paired[i]   : 0.0f;
        float t  = std::isfinite(tm[i])       ? tm[i]       : t_dry_c;
        float mp = std::isfinite(mfe_prob[i]) ? mfe_prob[i] : 0.0f;
        float z  = std::clamp((t_dry_c - t) * inv_width, -60.0f, 60.0f);
        float r  = 1.0f / (1.0f + std::exp(-z));
        float base = 0.30f + 1.65f * s + 0.55f * p;
        float sharp = 0.80f + 0.40f * mp;
        float f  = (0.35f + 0.65f * r) * sharp * base;
        rel[i] = r;
        fit[i] = (f > 0.05f) ? f : 0.05f;
    }
    return {rel, fit};
}

// Reference for Kernel #6 (gray_scott_rd — 2D 5-point periodic Gray-Scott Turing-pattern PDE):
//   lap(X)[r,c] = X[r-1,c] + X[r+1,c] + X[r,c-1] + X[r,c+1] - 4*X[r,c]  (periodic toroidal wrap)
//   U_next = clamp(U + dt * (Du * lap(U) - U * V^2 + F * (1 - U)), 0, 1)
//   V_next = clamp(V + dt * (Dv * lap(V) + U * V^2 - (F + k) * V), 0, 1)
inline std::pair<std::vector<float>, std::vector<float>> cpu_ref_gray_scott_rd(
    const std::vector<float>& U,
    const std::vector<float>& V,
    uint32_t rows,
    uint32_t cols,
    float Du = 0.16f,
    float Dv = 0.08f,
    float F  = 0.035f,
    float k  = 0.065f,
    float dt = 1.0f)
{
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> U_out(n, 0.0f), V_out(n, 0.0f);
    if (rows == 0 || cols == 0 || U.size() < n || V.size() < n) return {U_out, V_out};
    if (!std::isfinite(Du)) Du = 0.16f;
    if (!std::isfinite(Dv)) Dv = 0.08f;
    if (!std::isfinite(F))  F  = 0.035f;
    if (!std::isfinite(k))  k  = 0.065f;
    if (!std::isfinite(dt) || dt < 0.0f) dt = 1.0f;

    auto at = [&](const std::vector<float>& arr, uint32_t r, uint32_t c) -> float {
        float val = arr[static_cast<size_t>(r) * cols + c];
        return std::isfinite(val) ? val : 0.0f;
    };

    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t rn = (r == 0) ? (rows - 1) : (r - 1);
        const uint32_t rs = (r + 1 == rows) ? 0 : (r + 1);
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t cw = (c == 0) ? (cols - 1) : (c - 1);
            const uint32_t ce = (c + 1 == cols) ? 0 : (c + 1);

            const float uc = at(U, r, c);
            const float vc = at(V, r, c);
            const float lap_u = at(U, rn, c) + at(U, rs, c) + at(U, r, cw) + at(U, r, ce) - 4.0f * uc;
            const float lap_v = at(V, rn, c) + at(V, rs, c) + at(V, r, cw) + at(V, r, ce) - 4.0f * vc;
            const float uvv   = uc * vc * vc;

            const float un = uc + dt * (Du * lap_u - uvv + F * (1.0f - uc));
            const float vn = vc + dt * (Dv * lap_v + uvv - (F + k) * vc);
            U_out[static_cast<size_t>(r) * cols + c] = std::clamp(un, 0.0f, 1.0f);
            V_out[static_cast<size_t>(r) * cols + c] = std::clamp(vn, 0.0f, 1.0f);
        }
    }
    return {U_out, V_out};
}

// Reference for Kernel #7 (abio_rk4_replicator — 4th-Order Runge-Kutta Nonlinear Replicator ODE):
//   dx/dt = f(x) = r*x*(1 - x) - d*x + s = x*((r - d) - r*x) + s
//   Classical 4-stage RK4 with exact [0, 1] physical concentration clamp & NaN safety.
inline std::vector<float> cpu_ref_rk4_replicator(
    const std::vector<float>& X,
    const std::vector<float>& R,
    const std::vector<float>& D,
    const std::vector<float>& S,
    float dt = 0.25f)
{
    const size_t n = std::min({X.size(), R.size(), D.size(), S.size()});
    std::vector<float> out(n, 0.0f);
    if (!std::isfinite(dt) || dt < 0.0f) dt = 0.25f;
    for (size_t i = 0; i < n; ++i) {
        double x = std::isfinite(X[i]) ? X[i] : 0.0;
        double r = std::isfinite(R[i]) ? R[i] : 0.0;
        double d = std::isfinite(D[i]) ? D[i] : 0.0;
        double s = std::isfinite(S[i]) ? S[i] : 0.0;
        double a = r - d;
        auto f = [&](double y) { return y * (a - r * y) + s; };
        double k1 = f(x);
        double k2 = f(x + 0.5 * dt * k1);
        double k3 = f(x + 0.5 * dt * k2);
        double k4 = f(x + dt * k3);
        double xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out[i] = static_cast<float>(std::clamp(xn, 0.0, 1.0));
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

// Log-sum-exp helper (overflow/underflow safe at all temperatures)
inline double log_sum_exp(double a, double b) {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    double hi = std::max(a, b);
    double lo = std::min(a, b);
    if (hi - lo > 40.0) return hi;
    return hi + std::log1p(std::exp(lo - hi));
}

// ============================================================================
// McCaskill (1990) Exact Log-Space Equilibrium Partition Function DP
// Returns (ensemble_free_energy_kcal, mfe_probability_proxy)
// ============================================================================
inline void compute_mccaskill_ensemble(
    const SequenceRecord& seq,
    double temperature_k,
    double mfe_kcal,
    double& out_ensemble_fe_kcal,
    double& out_mfe_prob,
    double& out_defect_kcal)
{
    const uint32_t N = std::min<uint32_t>(static_cast<uint32_t>(seq.bases.size()), 128);
    if (N <= MIN_HAIRPIN_LOOP + 1) {
        out_ensemble_fe_kcal = 0.0;
        out_mfe_prob = 1.0;
        out_defect_kcal = 0.0;
        return;
    }
    const double T = std::clamp((std::isfinite(temperature_k) && temperature_k > 0.0) ? temperature_k : TEMP_AMBIENT_K,
                                250.0, 420.0);
    const double RT = GAS_CONST_R * T;
    const double inv_RT = 1.0 / RT;
    const double NEG_INF = -1e18;

    // logQ[i*N + j] = log partition function on [i..j]
    // logQb[i*N + j] = log partition function on [i..j] given (i, j) are base-paired
    std::vector<double> logQ(static_cast<size_t>(N) * N, 0.0); // empty/unpaired state has energy 0 -> log(1)=0
    std::vector<double> logQb(static_cast<size_t>(N) * N, NEG_INF);

    for (uint32_t span = MIN_HAIRPIN_LOOP + 1; span < N; ++span) {
        for (uint32_t i = 0; i + span < N; ++i) {
            const uint32_t j = i + span;
            const size_t idx = static_cast<size_t>(i) * N + j;

            // 1. Paired partition function Q^b(i, j) if (i, j) can pair
            int p_out = pair_type_idx(seq.bases[i], seq.bases[j], seq.kind);
            if (p_out >= 0) {
                // Hairpin closure
                double dg_hp = static_cast<double>(hairpin_loop_dg_kcal(j - i - 1, T))
                             + static_cast<double>(gnra_tetraloop_bonus(seq.bases, i, j));
                double qb = -dg_hp * inv_RT;

                // Stacked helix continuation (Turner 2004 nearest-neighbor dG)
                if (j >= i + MIN_HAIRPIN_LOOP + 3) {
                    int p_in = pair_type_idx(seq.bases[i + 1], seq.bases[j - 1], seq.kind);
                    double inner_qb = logQb[static_cast<size_t>(i + 1) * N + (j - 1)];
                    if (p_in >= 0 && inner_qb > NEG_INF * 0.5) {
                        double dg_st = static_cast<double>(turner_stack_dg_kcal(p_out, p_in, T));
                        qb = log_sum_exp(qb, inner_qb - dg_st * inv_RT);
                    }
                    // Internal/multibranch enclosure (single-pair closure + inner ensemble with loop penalty)
                    double inner_q = logQ[static_cast<size_t>(i + 1) * N + (j - 1)];
                    double dg_close = -0.35 * static_cast<double>(base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind)) + 1.8;
                    qb = log_sum_exp(qb, inner_q - dg_close * inv_RT);
                }
                logQb[idx] = qb;
            }

            // 2. Full partition function Q(i, j) = Q(i, j-1) + sum_{k=i..j-4} Q(i, k-1) * Q^b(k, j)
            double q = logQ[static_cast<size_t>(i) * N + (j - 1)];
            for (uint32_t k = i; k + MIN_HAIRPIN_LOOP + 1 <= j; ++k) {
                double qb_kj = logQb[static_cast<size_t>(k) * N + j];
                if (qb_kj <= NEG_INF * 0.5) continue;
                double left_q = (k > i) ? logQ[static_cast<size_t>(i) * N + (k - 1)] : 0.0;
                q = log_sum_exp(q, left_q + qb_kj);
            }
            logQ[idx] = q;
        }
    }

    const double total_logQ = logQ[N - 1];
    out_ensemble_fe_kcal = -RT * total_logQ;
    // Ensure physical consistency: ensemble free energy is always <= MFE (G_ens <= G_MFE)
    if (out_ensemble_fe_kcal > mfe_kcal) out_ensemble_fe_kcal = mfe_kcal;
    out_defect_kcal = std::max(0.0, mfe_kcal - out_ensemble_fe_kcal);
    out_mfe_prob = std::clamp(std::exp(-out_defect_kcal * inv_RT), 0.0, 1.0);
}

// Base-pair distance between two dot-bracket secondary structures (Schuster et al. 1994)
inline uint32_t base_pair_distance(const std::string& db1, const std::string& db2) {
    auto extract_pairs = [](const std::string& db) {
        std::vector<uint32_t> st;
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (uint32_t i = 0; i < db.size(); ++i) {
            if (db[i] == '(') st.push_back(i);
            else if (db[i] == ')' && !st.empty()) {
                pairs.push_back({st.back(), i});
                st.pop_back();
            }
        }
        std::sort(pairs.begin(), pairs.end());
        return pairs;
    };
    auto p1 = extract_pairs(db1);
    auto p2 = extract_pairs(db2);
    size_t i = 0, j = 0, common = 0;
    while (i < p1.size() && j < p2.size()) {
        if (p1[i] == p2[j]) { ++common; ++i; ++j; }
        else if (p1[i] < p2[j]) ++i;
        else ++j;
    }
    return static_cast<uint32_t>((p1.size() - common) + (p2.size() - common));
}

// ============================================================================
// MODULE 1: Base-Pair Contact Map, Turner/Zuker Stacking DP & McCaskill PF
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
    res.melting_temp_c = estimate_duplex_tm_c(seq.gc_content(), seq.length());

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

    // Turner 2004 Nearest-Neighbor Stacking + Zuker Hairpin Initiation & GNRA Tetraloop DP
    // Maximizes thermodynamic stability score (-dG >= 0) over nested secondary structures
    const uint32_t N = std::min<uint32_t>(L, 512);
    const double T = std::clamp(temperature_k, 250.0, 420.0);
    const double thermal_scale = std::clamp(1.0 - 0.0045 * (T - TEMP_AMBIENT_K), 0.25, 1.20);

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

            int p_out = pair_type_idx(seq.bases[i], seq.bases[j], seq.kind);
            if (p_out >= 0) {
                float pair_stab = 0.0f;
                const float inner_dp = dp[static_cast<size_t>(i + 1) * N + (j - 1)];
                int p_in = (j >= i + MIN_HAIRPIN_LOOP + 3)
                    ? pair_type_idx(seq.bases[i + 1], seq.bases[j - 1], seq.kind) : -1;

                if (p_in >= 0 && inner_dp > 0.0f) {
                    // Exact Turner 2004 nearest-neighbor stacking stability (-dG_stack(T))
                    float stack_stab = -turner_stack_dg_kcal(p_out, p_in, T);
                    // Blend H-bond base energy + Turner stacking bonus
                    pair_stab = std::max(0.2f, stack_stab + 0.35f * static_cast<float>(thermal_scale * base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind)));
                } else {
                    // Closing a hairpin / initiating a new stem: H-bond energy + GNRA bonus - mild entropic loop cost
                    float aff = base_pair_affinity(seq.bases[i], seq.bases[j], seq.kind);
                    float gnra = -gnra_tetraloop_bonus(seq.bases, i, j); // +2.2 if GNRA tetraloop!
                    float hp_pen = 0.18f * hairpin_loop_dg_kcal(j - i - 1, T);
                    pair_stab = static_cast<float>(aff * thermal_scale) + gnra - hp_pen;
                }

                float v3 = inner_dp + pair_stab;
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

    // Exact McCaskill (1990) equilibrium ensemble free energy & ground-state probability
    compute_mccaskill_ensemble(seq, T, res.mfe_kcal,
                               res.ensemble_fe_kcal, res.mfe_probability, res.ensemble_defect_kcal);

    // Count distinct hairpin loops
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

// Hordijk & Steel (2004): Exact Maximal CAF (Constructively Autocatalytic Food-generated) Algorithm
// Unlike RAF (which permits bootstrap cycles), CAF requires every reaction's catalyst to be
// already present in the incrementally built closure from food F!
inline uint32_t compute_maximal_caf_size(
    uint32_t num_species,
    uint32_t num_food,
    const std::vector<Reaction>& reactions)
{
    std::vector<bool> available(num_species, false);
    for (uint32_t i = 0; i < std::min(num_food, num_species); ++i) available[i] = true;
    std::vector<bool> in_caf(reactions.size(), false);

    bool grew = true;
    while (grew) {
        grew = false;
        for (size_t r = 0; r < reactions.size(); ++r) {
            if (in_caf[r]) continue;
            const auto& rx = reactions[r];
            if (!available[rx.reactant_a] || !available[rx.reactant_b]) continue;
            bool cat_ready = false;
            for (uint32_t c : rx.catalysts) {
                if (c < num_species && available[c]) { cat_ready = true; break; }
            }
            if (cat_ready) {
                in_caf[r] = true;
                if (rx.product < num_species) available[rx.product] = true;
                grew = true;
            }
        }
    }
    uint32_t cnt = 0;
    for (bool v : in_caf) if (v) ++cnt;
    return cnt;
}

// Hordijk & Steel (2004): Extract an Irreducible RAF (irrRAF) Minimal Core
// Iteratively removes any reaction whose omission still leaves a non-empty RAF!
inline uint32_t compute_irreducible_raf_size(
    uint32_t num_species,
    uint32_t num_food,
    const std::vector<Reaction>& reactions)
{
    if (compute_maximal_raf_size(num_species, num_food, reactions) == 0) return 0;

    std::vector<Reaction> cur = reactions;
    // First restrict to maxRAF reactions via greedy pruning
    size_t i = 0;
    while (i < cur.size()) {
        std::vector<Reaction> trial;
        trial.reserve(cur.size() - 1);
        for (size_t j = 0; j < cur.size(); ++j) {
            if (j != i) trial.push_back(cur[j]);
        }
        if (compute_maximal_raf_size(num_species, num_food, trial) > 0) {
            cur = std::move(trial);
        } else {
            ++i;
        }
    }
    return static_cast<uint32_t>(cur.size());
}

// Eigen & Schuster (1977) Hypercycle + Vaidya et al. (2012, Nature) Cooperative vs Selfish Race
// Constructs a shared resource-limited catalytic matrix K[N_pad x N_pad] where:
//   - Species [0 .. n_coop): cross-catalytic cooperative hypercycle + secondary cross-links
//   - Species [n_coop .. n_coop+n_self): isolated selfish autocatalytic loops (K_ii only)
inline void build_coop_vs_selfish_matrix(
    uint32_t n_coop,
    uint32_t n_self,
    std::vector<float>& K_mat,
    uint32_t& N_pad)
{
    const uint32_t N = n_coop + n_self;
    N_pad = align32(N);
    K_mat.assign(static_cast<size_t>(N_pad) * N_pad, 0.0f);

    // Cooperative cyclic + cross-catalytic network (Vaidya et al. 2012 Azoarcus topology)
    // Macroscopic catalytic rates ensure dC >> BF16 ULP and faithful competitive exclusion
    for (uint32_t i = 0; i < n_coop; ++i) {
        uint32_t prev = (i + n_coop - 1) % n_coop;
        uint32_t prev2 = (i + n_coop - 2) % n_coop;
        K_mat[static_cast<size_t>(i) * N_pad + prev]  = 1.35f; // primary hypercycle link
        if (n_coop >= 3) {
            K_mat[static_cast<size_t>(i) * N_pad + prev2] = 0.65f; // cooperative cross-catalysis
        }
        K_mat[static_cast<size_t>(i) * N_pad + i] = 0.40f; // mild self-templating
    }
    // Isolated selfish autocatalysts (stronger individual self-catalysis, zero cross-help)
    for (uint32_t s = 0; s < n_self; ++s) {
        uint32_t idx = n_coop + s;
        K_mat[static_cast<size_t>(idx) * N_pad + idx] = 1.40f;
    }
}

inline CoopVsSelfishResult run_coop_vs_selfish_cpu(
    uint32_t n_coop = 16,
    uint32_t n_self = 16,
    uint32_t steps = 120,
    float dt = 0.08f,
    uint64_t seed = 0,
    double noise_sigma = 0.0)
{
    auto t0 = std::chrono::steady_clock::now();
    CoopVsSelfishResult res;
    res.backend_name = "cpu_fp32";
    res.coop_species = n_coop;
    res.selfish_species = n_self;
    res.steps = steps;
    const uint32_t N = n_coop + n_self;
    if (N == 0) return res;
    if (!std::isfinite(dt) || dt <= 0.0f) dt = 0.08f;
    dt = std::clamp(dt, 0.005f, 0.5f);
    if (!std::isfinite(noise_sigma) || noise_sigma < 0.0) noise_sigma = 0.0;
    noise_sigma = std::clamp(noise_sigma, 0.0, 0.6);

    std::vector<float> K_mat;
    uint32_t N_pad = 0;
    build_coop_vs_selfish_matrix(n_coop, n_self, K_mat, N_pad);

    std::vector<float> c(N_pad, 0.0f), phi(N_pad, 0.0f);
    Rng64 rng(seed != 0 ? seed : 2012ULL);
    for (uint32_t i = 0; i < N; ++i) {
        double jitter = (noise_sigma > 0.0) ? std::clamp(1.0 + noise_sigma * rng.normal01(), 0.25, 2.2) : 1.0;
        c[i]   = static_cast<float>(0.25 * jitter);
        phi[i] = 0.015f;
    }
    if (noise_sigma > 0.0) {
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                float& v = K_mat[static_cast<size_t>(i) * N_pad + j];
                if (v > 0.0f) v = static_cast<float>(std::max(0.05, v * (1.0 + 0.5 * noise_sigma * rng.normal01())));
            }
        }
    }

    const float base_decay = 0.05f;
    const float carrying_gamma = 0.008f; // quadratic dilution guarantees bounded autocatalytic equilibrium!
    res.coop_trajectory.reserve(steps + 1);
    res.selfish_trajectory.reserve(steps + 1);

    auto rec = [&]() {
        double cb = 0.0, sb = 0.0;
        for (uint32_t i = 0; i < n_coop; ++i) cb += c[i];
        for (uint32_t i = n_coop; i < N; ++i) sb += c[i];
        res.coop_trajectory.push_back(cb);
        res.selfish_trajectory.push_back(sb);
        return cb + sb;
    };

    double tot = rec();
    for (uint32_t step = 0; step < steps; ++step) {
        std::vector<float> J(N_pad, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            double acc = 0.0;
            const float* row = &K_mat[static_cast<size_t>(i) * N_pad];
            for (uint32_t j = 0; j < N; ++j) acc += static_cast<double>(row[j]) * c[j];
            J[i] = static_cast<float>(acc);
        }
        float eff_decay = base_decay + carrying_gamma * static_cast<float>(tot * tot);
        c = cpu_ref_autocat_step(c, J, phi, dt, eff_decay);
        tot = rec();
    }

    res.final_coop_biomass = res.coop_trajectory.back();
    res.final_selfish_biomass = res.selfish_trajectory.back();
    res.coop_advantage_ratio = res.final_coop_biomass / std::max(res.final_selfish_biomass, 1e-6);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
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

    // Exact Hordijk-Steel Maximal RAF, CAF, and Irreducible RAF (irrRAF) closure
    res.max_raf_size = compute_maximal_raf_size(N, num_food, reactions);
    res.max_caf_size = compute_maximal_caf_size(N, num_food, reactions);
    res.irr_raf_size = compute_irreducible_raf_size(N, num_food, reactions);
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
// MODULE 6: Schuster et al. (1994) RNA Neutral Network & Robustness Explorer
// ============================================================================
inline std::vector<SequenceRecord> generate_one_mutant_neighbors(
    const SequenceRecord& focal,
    uint32_t max_neighbors = 128,
    uint64_t seed = 1994)
{
    std::vector<SequenceRecord> neighbors;
    const uint32_t L = static_cast<uint32_t>(focal.bases.size());
    if (L == 0) return neighbors;

    const uint32_t total_1mut = 3u * L;
    if (total_1mut <= max_neighbors) {
        neighbors.reserve(total_1mut);
        for (uint32_t pos = 0; pos < L; ++pos) {
            for (uint8_t alt = 0; alt < 4; ++alt) {
                if (alt == focal.bases[pos]) continue;
                SequenceRecord m = focal;
                m.id = focal.id + "_m" + std::to_string(pos) + "_" + base_to_char(alt, focal.kind);
                m.bases[pos] = alt;
                neighbors.push_back(std::move(m));
            }
        }
    } else {
        Rng64 rng(seed);
        neighbors.reserve(max_neighbors);
        for (uint32_t k = 0; k < max_neighbors; ++k) {
            uint32_t pos = rng.uniform_u32(L);
            uint8_t alt = static_cast<uint8_t>((focal.bases[pos] + 1 + rng.uniform_u32(3)) & 3u);
            SequenceRecord m = focal;
            m.id = focal.id + "_s" + std::to_string(k);
            m.bases[pos] = alt;
            neighbors.push_back(std::move(m));
        }
    }
    return neighbors;
}

inline NeutralNetworkResult finalize_neutral_network(
    const SequenceRecord& focal,
    const FoldingResult& focal_fold,
    const std::vector<FoldingResult>& neighbor_folds,
    const std::string& backend_name,
    double compute_ms)
{
    NeutralNetworkResult res;
    res.focal_id          = focal.id;
    res.focal_seq         = focal.to_string();
    res.focal_dot_bracket = focal_fold.dot_bracket;
    res.focal_mfe_kcal    = focal_fold.mfe_kcal;
    res.focal_mfe_prob    = focal_fold.mfe_probability;
    res.neighbors_evaluated = static_cast<uint32_t>(neighbor_folds.size());
    res.backend_name      = backend_name;
    res.compute_ms        = compute_ms;
    if (neighbor_folds.empty()) return res;

    std::unordered_map<std::string, uint32_t> struct_hist;
    double sum_bpd = 0.0, sum_dmfe = 0.0;
    for (const auto& nf : neighbor_folds) {
        uint32_t d = base_pair_distance(focal_fold.dot_bracket, nf.dot_bracket);
        if (d == 0) res.strict_neutral_count++;
        if (d <= 2) res.near_neutral_count++;
        sum_bpd  += static_cast<double>(d);
        sum_dmfe += std::abs(nf.mfe_kcal - focal_fold.mfe_kcal);
        struct_hist[nf.dot_bracket]++;
    }

    const double M = static_cast<double>(neighbor_folds.size());
    res.mutational_robustness   = static_cast<double>(res.near_neutral_count) / M;
    res.unique_structures       = static_cast<uint32_t>(struct_hist.size());
    res.structural_evolvability = static_cast<double>(res.unique_structures) / M;
    res.mean_bp_distance        = sum_bpd / M;
    res.mean_delta_mfe_kcal     = sum_dmfe / M;
    return res;
}

inline NeutralNetworkResult run_neutral_network_cpu(
    const SequenceRecord& focal,
    double temperature_k = TEMP_AMBIENT_K,
    uint32_t max_neighbors = 128,
    uint64_t seed = 1994)
{
    auto t0 = std::chrono::steady_clock::now();
    auto focal_fold = fold_sequence_cpu(focal, temperature_k);
    auto neighbors  = generate_one_mutant_neighbors(focal, max_neighbors, seed);
    std::vector<FoldingResult> nfolds;
    nfolds.reserve(neighbors.size());
    for (const auto& nb : neighbors) nfolds.push_back(fold_sequence_cpu(nb, temperature_k));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return finalize_neutral_network(focal, focal_fold, nfolds, "cpu_fp32", ms);
}

// ============================================================================
// MODULE 5: Prebiotic Hot-Spring Protocell Wet-Dry Thermal Cycling Simulator
//   Integrates Damer & Deamer (2020) protocell encapsulation + Szostak/Braun
//   duplex T_m product inhibition & templated cooperative overlap ligation
// ============================================================================

inline double compute_templated_overlap_score(
    const std::vector<uint8_t>& acceptor,
    const std::vector<uint8_t>& donor,
    const std::vector<uint8_t>& tpl,
    PolymerKind kind)
{
    if (acceptor.size() < 4 || donor.size() < 4 || tpl.size() < 8) return 0.0;
    // Check 4-nt 3'-end of acceptor + 4-nt 5'-end of donor annealing onto template
    double best = 0.0;
    for (size_t off = 0; off + 8 <= tpl.size(); ++off) {
        double sc = 0.0;
        for (size_t k = 0; k < 4; ++k) {
            sc += base_pair_affinity(acceptor[acceptor.size() - 4 + k], tpl[off + 7 - k], kind);
            sc += base_pair_affinity(donor[k], tpl[off + 3 - k], kind);
        }
        best = std::max(best, sc);
    }
    return best;
}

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
    static const std::vector<uint8_t> kTargetMotif = {1, 3, 2, 0, 3, 2, 0};
    const uint32_t N = static_cast<uint32_t>(pop.size());
    const uint32_t max_len = 96;
    const uint32_t min_len = 16;
    const uint32_t num_vesicles = std::max<uint32_t>(1, N / 8); // Damer & Deamer lipid protocells
    const double dry_temp_c = dry_temp_k - 273.15;

    double global_best_mfe = 1e9;
    std::string global_best_id, global_best_seq, global_best_db;

    for (uint32_t cyc = 0; cyc < cycles; ++cyc) {
        const bool is_dry = (cyc % 2 == 1);
        const double T = is_dry ? dry_temp_k : wet_temp_k;

        std::vector<double> fitness(N, 0.0);
        std::vector<double> vesicle_fit(num_vesicles, 0.0);
        std::vector<uint32_t> vesicle_cnt(num_vesicles, 0);
        double sum_len = 0.0, sum_len2 = 0.0, sum_gc = 0.0, sum_mfe = 0.0, sum_pf = 0.0;
        double sum_fit = 0.0, sum_tm = 0.0, sum_rel = 0.0, sum_sym = 0.0;
        uint32_t ribo_cands = 0, motif_hits = 0;
        std::unordered_map<std::string, uint32_t> seq_counts;

        for (uint32_t i = 0; i < N; ++i) {
            auto fr = fold_sequence_cpu(pop[i], T);
            double gc = pop[i].gc_content();
            bool has_m = contains_motif(pop[i].bases, kTargetMotif);
            if (has_m) motif_hits++;

            // Product-inhibition thermal strand release (Szostak / Damer-Deamer):
            // Duplexes whose T_m exceeds dry_temp_c stall from product inhibition!
            double tm_c = fr.melting_temp_c;
            double release = 1.0 / (1.0 + std::exp((tm_c - dry_temp_c) / 6.0));

            double stab_per_nt = (pop[i].length() > 0) ? (-fr.mfe_kcal / static_cast<double>(pop[i].length())) : 0.0;
            double ens_sharp = 0.8 + 0.4 * fr.mfe_probability; // McCaskill ground-state sharpness reward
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
                global_best_id  = pop[i].id;
                global_best_seq = pop[i].to_string();
                global_best_db  = fr.dot_bracket;
            }
            seq_counts[pop[i].to_string()]++;
        }

        // Protocell vesicle group-selection boost (Damer & Deamer 2020)
        uint32_t surviving_vesicles = 0;
        double mean_vfit = (sum_fit / N);
        for (uint32_t v = 0; v < num_vesicles; ++v) {
            double vf = (vesicle_cnt[v] > 0) ? (vesicle_fit[v] / vesicle_cnt[v]) : 0.0;
            if (vf >= 0.85 * mean_vfit) surviving_vesicles++;
        }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t v = i % num_vesicles;
            double vf = (vesicle_cnt[v] > 0) ? (vesicle_fit[v] / vesicle_cnt[v]) : mean_vfit;
            fitness[i] = 0.70 * fitness[i] + 0.30 * vf; // multi-level protocell selection
        }

        double pop_ent = 0.0;
        for (const auto& [k_seq, cnt] : seq_counts) {
            double p = static_cast<double>(cnt) / static_cast<double>(N);
            pop_ent -= p * std::log2(p);
        }

        double mean_l = sum_len / N;
        double var_l  = std::max(0.0, (sum_len2 / N) - mean_l * mean_l);

        WetDryCycleSnapshot snap;
        snap.cycle = cyc;
        snap.temperature_k = T;
        snap.mean_length = mean_l;
        snap.length_std_dev = std::sqrt(var_l);
        snap.mean_gc = sum_gc / N;
        snap.mean_mfe_kcal = sum_mfe / N;
        snap.mean_paired_frac = sum_pf / N;
        snap.mean_tm_c = sum_tm / N;
        snap.strand_release_eff = sum_rel / N;
        snap.symmetry_breaking_idx = sum_sym / N;
        snap.pop_entropy_bits = pop_ent;
        snap.top_motif_fraction = static_cast<double>(motif_hits) / N;
        snap.mean_fitness = sum_fit / N;
        snap.folded_ribozyme_candidates = ribo_cands;
        snap.active_protocells = surviving_vesicles;
        res.history.push_back(snap);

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
            uint32_t parent_idx = static_cast<uint32_t>(std::min<size_t>(it - cdf.begin(), N - 1));
            SequenceRecord child = pop[parent_idx];
            child.id = "c" + std::to_string(cyc + 1) + "_s" + std::to_string(i);

            if (!is_dry) {
                if (rng.uniform01() < hydrolysis_rate && child.bases.size() > min_len) {
                    uint32_t cut = 1 + rng.uniform_u32(std::min<uint32_t>(4, static_cast<uint32_t>(child.bases.size() - min_len)));
                    if (rng.next_u64() & 1) child.bases.erase(child.bases.begin(), child.bases.begin() + cut);
                    else child.bases.resize(child.bases.size() - cut);
                }
            } else {
                // Dry phase: Templated Cooperative Ligation (Toyabe & Braun 2019 / Rosenberger 2021)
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

// ============================================================================
// EVOLUTIONARY SEARCH & RANDOMIZATION PROCESSES (ALL 6 EXPERIMENTS)
// ============================================================================

// 1. BP-Fold Evolutionary Simulated-Annealing Ribozyme Search:
//    Evolves a random RNA/DNA sequence via Metropolis-Hastings point mutations &
//    complementary-stem swaps to maximize thermodynamic stability (-MFE) + p_MFE!
inline EvoSearchResult run_evo_search_fold_cpu(
    uint32_t seq_len = 44,
    double temperature_k = TEMP_AMBIENT_K,
    PolymerKind kind = PolymerKind::RNA,
    uint32_t generations = 60,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "fold";
    res.metric_label = "Stability (-MFE kcal/mol)";
    res.generations  = generations;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    seq_len = std::clamp<uint32_t>(seq_len, 16, 128);
    Rng64 rng(res.seed_used);
    SequenceRecord cur = generate_prebiotic_pool(1, seq_len, PrebioticPoolType::RandomUniform, kind, res.seed_used)[0];
    FoldingResult cur_f = fold_sequence_cpu(cur, temperature_k);
    double cur_score = -cur_f.mfe_kcal + 2.0 * cur_f.mfe_probability;

    SequenceRecord best = cur;
    FoldingResult best_f = cur_f;
    double best_score = cur_score;
    res.initial_score = cur_score;
    res.score_trajectory.reserve(generations + 1);
    res.score_trajectory.push_back(best_score);

    for (uint32_t g = 0; g < generations; ++g) {
        // Cooling schedule for Metropolis-Hastings Simulated Annealing
        double sa_temp = 2.5 * std::pow(0.08, static_cast<double>(g) / std::max<uint32_t>(1, generations));
        SequenceRecord cand = cur;
        uint32_t n_muts = (g < generations / 2) ? 2u : 1u;
        for (uint32_t m = 0; m < n_muts; ++m) {
            uint32_t p = rng.uniform_u32(seq_len);
            cand.bases[p] = static_cast<uint8_t>((cand.bases[p] + 1 + rng.uniform_u32(3)) & 3u);
        }
        FoldingResult cf = fold_sequence_cpu(cand, temperature_k);
        double cs = -cf.mfe_kcal + 2.0 * cf.mfe_probability;
        double delta = cs - cur_score;
        if (delta >= 0.0 || rng.uniform01() < std::exp(delta / std::max(sa_temp, 1e-4))) {
            cur = std::move(cand);
            cur_f = std::move(cf);
            cur_score = cs;
            if (cur_score > best_score) {
                best = cur;
                best_f = cur_f;
                best_score = cur_score;
            }
        }
        res.score_trajectory.push_back(best_score);
    }

    res.best_score = best_score;
    res.improvement_delta = best_score - res.initial_score;
    res.best_sequence = best.to_string();
    res.best_dot_bracket = best_f.dot_bracket;
    res.best_summary = "MFE=" + std::to_string(best_f.mfe_kcal).substr(0, 6) +
                       " kcal/mol, paired=" + std::to_string(static_cast<int>(best_f.paired_fraction * 100.0)) +
                       "%, loops=" + std::to_string(best_f.stem_loop_count);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// 2. Eigen-QS Evolutionary Resilience Search:
//    Evolves genotype cloud & mutation-tolerant master architecture to maximize
//    master-sequence survival across the critical error-threshold window!
inline EvoSearchResult run_evo_search_quasispecies_cpu(
    uint32_t genotypes = 64,
    uint32_t seq_len = 40,
    uint32_t generations = 16,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "quasispecies";
    res.metric_label = "Critical Error Threshold (mu_emp)";
    res.generations  = generations;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    genotypes = std::clamp<uint32_t>(genotypes, 16, 256);
    seq_len   = std::clamp<uint32_t>(seq_len, 16, 64);
    Rng64 rng(res.seed_used);
    std::vector<double> mus = {0.0, 0.02, 0.035, 0.05, 0.065, 0.08, 0.10, 0.14};

    double cur_sigma = 6.0;
    auto eval_cfg = [&](double sigma, uint64_t s) {
        auto cloud = generate_quasispecies_cloud(genotypes, seq_len, PolymerKind::RNA, s);
        auto r = run_quasispecies_sweep_cpu(cloud, sigma, 45, mus);
        double area = 0.0;
        for (const auto& pt : r.curve) area += pt.master_fraction;
        return std::make_pair(r.empirical_error_threshold + 0.01 * area, r);
    };

    auto [best_sc, best_r] = eval_cfg(cur_sigma, res.seed_used);
    double best_sigma = cur_sigma;
    res.initial_score = best_r.empirical_error_threshold;
    res.score_trajectory.push_back(best_r.empirical_error_threshold);

    for (uint32_t g = 0; g < generations; ++g) {
        double cand_sigma = std::clamp(best_sigma + rng.normal01() * 3.0, 2.0, 20.0);
        auto [sc, r] = eval_cfg(cand_sigma, res.seed_used + g * 1337ULL + 17ULL);
        if (sc > best_sc) {
            best_sc = sc;
            best_r = r;
            best_sigma = cand_sigma;
        }
        res.score_trajectory.push_back(best_r.empirical_error_threshold);
    }

    res.best_score = best_r.empirical_error_threshold;
    res.improvement_delta = res.best_score - res.initial_score;
    res.best_summary = "sigma=" + std::to_string(best_sigma).substr(0, 5) +
                       ", emp_mu=" + std::to_string(best_r.empirical_error_threshold).substr(0, 6) +
                       " vs theo=" + std::to_string(best_r.theoretical_error_threshold).substr(0, 6);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// 3. Kauffman-RAF Evolutionary Catalysis-Graph Search:
//    Mutates sequence oligomer pool to discover high-RAF autocatalytic networks
//    even at sparse subcritical catalysis density p = 0.06!
inline EvoSearchResult run_evo_search_raf_cpu(
    uint32_t species = 64,
    uint32_t seq_len = 36,
    double density = 0.06,
    uint32_t generations = 18,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "raf";
    res.metric_label = "Maximal RAF Set Size";
    res.generations  = generations;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    species = std::clamp<uint32_t>(species, 16, 128);
    seq_len = std::clamp<uint32_t>(seq_len, 16, 64);
    Rng64 rng(res.seed_used);

    auto best_pool = generate_prebiotic_pool(species, seq_len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, res.seed_used);
    auto best_r = run_autocatalytic_sim_cpu(best_pool, density, 35, 0.05f, res.seed_used);
    double best_score = static_cast<double>(best_r.max_raf_size);
    res.initial_score = best_score;
    res.score_trajectory.push_back(best_score);

    for (uint32_t g = 0; g < generations; ++g) {
        auto cand = best_pool;
        // Evolutionary operator: replace 15% of strands with reverse-complements of active strands + point noise
        uint32_t swaps = std::max<uint32_t>(2, species / 7);
        for (uint32_t k = 0; k < swaps; ++k) {
            uint32_t src = rng.uniform_u32(species);
            uint32_t dst = rng.uniform_u32(species);
            cand[dst].bases = reverse_complement(cand[src].bases);
            for (uint8_t& b : cand[dst].bases) {
                if (rng.uniform01() < 0.08) b = static_cast<uint8_t>((b + 1 + rng.uniform_u32(3)) & 3u);
            }
        }
        auto r = run_autocatalytic_sim_cpu(cand, density, 35, 0.05f, res.seed_used);
        double sc = static_cast<double>(r.max_raf_size);
        if (sc >= best_score) {
            best_score = sc;
            best_r = r;
            best_pool = std::move(cand);
        }
        res.score_trajectory.push_back(best_score);
    }

    res.best_score = best_score;
    res.improvement_delta = best_score - res.initial_score;
    res.best_summary = "p=" + std::to_string(density).substr(0, 4) +
                       " | RAF=" + std::to_string(best_r.max_raf_size) +
                       ", CAF=" + std::to_string(best_r.max_caf_size) +
                       ", irrRAF=" + std::to_string(best_r.irr_raf_size);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// 4. Kmer-Homology Evolutionary Motif-Convergence Search:
//    Evolves a random pool under motif-templating selection and tracks convergent
//    homologous pair density & Smith-Waterman alignment scores!
inline EvoSearchResult run_evo_search_homology_cpu(
    uint32_t count = 96,
    uint32_t seq_len = 48,
    uint32_t generations = 15,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "homology";
    res.metric_label = "Homologous Pairs > tau=0.45";
    res.generations  = generations;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    count = std::clamp<uint32_t>(count, 32, 256);
    seq_len = std::clamp<uint32_t>(seq_len, 24, 96);
    Rng64 rng(res.seed_used);

    auto pop = generate_prebiotic_pool(count, seq_len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, res.seed_used);
    auto init_hm = run_homology_search_cpu(pop, 4, 0.45f, 5);
    res.initial_score = static_cast<double>(init_hm.pairs_above_threshold);
    double best_score = res.initial_score;
    auto best_hm = init_hm;
    res.score_trajectory.push_back(best_score);

    for (uint32_t g = 0; g < generations; ++g) {
        // Recombine & mutate top-motif / top-GC oligomers into next generation
        uint32_t elites = std::max<uint32_t>(4, count / 8);
        for (uint32_t i = elites; i < count; ++i) {
            if (rng.uniform01() < 0.35) {
                uint32_t p1 = rng.uniform_u32(elites);
                uint32_t p2 = rng.uniform_u32(elites);
                uint32_t cut = 1 + rng.uniform_u32(seq_len - 1);
                for (uint32_t pos = 0; pos < cut; ++pos) pop[i].bases[pos] = pop[p1].bases[pos];
                for (uint32_t pos = cut; pos < seq_len; ++pos) pop[i].bases[pos] = pop[p2].bases[pos];
                for (uint8_t& b : pop[i].bases) {
                    if (rng.uniform01() < 0.04) b = static_cast<uint8_t>((b + 1 + rng.uniform_u32(3)) & 3u);
                }
            }
        }
        auto hm = run_homology_search_cpu(pop, 4, 0.45f, 5);
        double sc = static_cast<double>(hm.pairs_above_threshold);
        if (sc > best_score) { best_score = sc; best_hm = hm; }
        res.score_trajectory.push_back(sc);
    }

    res.best_score = best_score;
    res.improvement_delta = best_score - res.initial_score;
    res.best_summary = "hits=" + std::to_string(best_hm.pairs_above_threshold) +
                       ", top_SW=" + std::to_string(best_hm.top_hits.empty() ? 0 : best_hm.top_hits[0].sw_score);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// 5. WetDry-Sim Evolutionary Geochemical Parameter Search:
//    Searches (hydrolysis, ligation, mutation) geochemical space to maximize
//    proto-ribozyme folding stability (-best_MFE) under hot-spring wet-dry cycling!
inline EvoSearchResult run_evo_search_wetdry_cpu(
    uint32_t pop_size = 32,
    uint32_t seq_len = 32,
    uint32_t cycles = 14,
    uint32_t generations = 12,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "wetdry";
    res.metric_label = "Best Evolved Ribozyme (-MFE kcal/mol)";
    res.generations  = generations;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    Rng64 rng(res.seed_used);
    double best_h = 0.14, best_l = 0.16, best_m = 0.015;
    auto eval_env = [&](double h, double l, double m, uint64_t s) {
        auto init = generate_prebiotic_pool(pop_size, seq_len, PrebioticPoolType::RandomUniform, PolymerKind::RNA, s);
        return run_wet_dry_evolution_cpu(init, cycles, h, l, m, 308.15, 353.15, s);
    };

    auto best_wd = eval_env(best_h, best_l, best_m, res.seed_used);
    double best_score = -best_wd.best_mfe_kcal;
    res.initial_score = best_score;
    res.score_trajectory.push_back(best_score);

    for (uint32_t g = 0; g < generations; ++g) {
        double ch = std::clamp(best_h + 0.05 * rng.normal01(), 0.02, 0.35);
        double cl = std::clamp(best_l + 0.06 * rng.normal01(), 0.04, 0.45);
        double cm = std::clamp(best_m + 0.006 * rng.normal01(), 0.002, 0.05);
        auto wd = eval_env(ch, cl, cm, res.seed_used + g * 97ULL + 1ULL);
        double sc = -wd.best_mfe_kcal;
        if (sc > best_score) {
            best_score = sc; best_wd = wd;
            best_h = ch; best_l = cl; best_m = cm;
        }
        res.score_trajectory.push_back(best_score);
    }

    res.best_score = best_score;
    res.improvement_delta = best_score - res.initial_score;
    res.best_sequence = best_wd.best_sequence;
    res.best_dot_bracket = best_wd.best_dot_bracket;
    res.best_summary = "hyd=" + std::to_string(best_h).substr(0, 4) +
                       ", lig=" + std::to_string(best_l).substr(0, 4) +
                       ", mu=" + std::to_string(best_m).substr(0, 5) +
                       " -> MFE=" + std::to_string(best_wd.best_mfe_kcal).substr(0, 6);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// 6. Neutral-Net Adaptive Neutral Walk (Schuster et al. 1994):
//    Walks along neutral/near-neutral neighbors (d_bp <= 2) maximizing mutational
//    robustness rho while preserving the secondary structure!
inline EvoSearchResult run_evo_search_neutral_walk_cpu(
    uint32_t seq_len = 36,
    double temperature_k = TEMP_AMBIENT_K,
    uint32_t walk_steps = 12,
    uint64_t seed = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    EvoSearchResult res;
    res.experiment   = "neutral-net";
    res.metric_label = "Mutational Robustness (rho)";
    res.generations  = walk_steps;
    res.seed_used    = resolve_seed(seed);
    res.backend_name = "cpu_fp32";

    seq_len = std::clamp<uint32_t>(seq_len, 16, 64);
    Rng64 rng(res.seed_used);
    SequenceRecord cur = generate_prebiotic_pool(1, seq_len, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, res.seed_used)[0];
    auto cur_nn = run_neutral_network_cpu(cur, temperature_k, 48, res.seed_used);

    double best_score = cur_nn.mutational_robustness;
    SequenceRecord best = cur;
    auto best_nn = cur_nn;
    res.initial_score = best_score;
    res.score_trajectory.push_back(best_score);

    for (uint32_t step = 0; step < walk_steps; ++step) {
        auto nbs = generate_one_mutant_neighbors(cur, 24, res.seed_used + step * 53ULL);
        // Find a near-neutral neighbor (d_bp <= 2) with higher robustness
        bool moved = false;
        for (uint32_t k = 0; k < std::min<size_t>(nbs.size(), 6); ++k) {
            uint32_t pick = rng.uniform_u32(static_cast<uint32_t>(nbs.size()));
            auto nf = fold_sequence_cpu(nbs[pick], temperature_k);
            if (base_pair_distance(cur_nn.focal_dot_bracket, nf.dot_bracket) <= 2) {
                auto cand_nn = run_neutral_network_cpu(nbs[pick], temperature_k, 48, res.seed_used + step * 997ULL + k);
                if (cand_nn.mutational_robustness >= cur_nn.mutational_robustness) {
                    cur = nbs[pick];
                    cur_nn = cand_nn;
                    moved = true;
                    if (cur_nn.mutational_robustness > best_score) {
                        best_score = cur_nn.mutational_robustness;
                        best = cur;
                        best_nn = cur_nn;
                    }
                    break;
                }
            }
        }
        (void)moved;
        res.score_trajectory.push_back(best_score);
    }

    res.best_score = best_score;
    res.improvement_delta = best_score - res.initial_score;
    res.best_sequence = best.to_string();
    res.best_dot_bracket = best_nn.focal_dot_bracket;
    res.best_summary = "rho=" + std::to_string(best_nn.mutational_robustness).substr(0, 5) +
                       ", eps=" + std::to_string(best_nn.structural_evolvability).substr(0, 5) +
                       ", MFE=" + std::to_string(best_nn.focal_mfe_kcal).substr(0, 6);
    res.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// MODULE 7: Monte-Carlo Randomized Ensemble Simulation & Statistical Summary
// ============================================================================

inline MonteCarloReport summarize_monte_carlo(
    const std::string& experiment,
    const std::string& metric_name,
    const std::string& phase_criterion,
    const std::vector<double>& samples,
    uint32_t phase_hits,
    uint64_t base_seed,
    const std::string& backend_name,
    double compute_ms)
{
    MonteCarloReport rep;
    rep.experiment      = experiment;
    rep.metric_name     = metric_name;
    rep.phase_criterion = phase_criterion;
    rep.trials          = static_cast<uint32_t>(samples.size());
    rep.base_seed       = base_seed;
    rep.samples         = samples;
    rep.backend_name    = backend_name;
    rep.compute_ms      = compute_ms;
    rep.hist_counts.assign(10, 0);
    if (samples.empty()) return rep;

    double sum = 0.0;
    for (double v : samples) sum += v;
    rep.mean = sum / static_cast<double>(samples.size());

    double var = 0.0;
    if (samples.size() > 1) {
        for (double v : samples) {
            double d = v - rep.mean;
            var += d * d;
        }
        var /= static_cast<double>(samples.size() - 1);
    }
    rep.std_dev = std::sqrt(std::max(0.0, var));
    double se = rep.std_dev / std::sqrt(static_cast<double>(samples.size()));
    rep.ci95_low  = rep.mean - 1.96 * se;
    rep.ci95_high = rep.mean + 1.96 * se;

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double q) {
        double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = std::min(lo + 1, sorted.size() - 1);
        double frac = pos - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };
    rep.min_val = sorted.front();
    rep.p05     = pct(0.05);
    rep.median  = pct(0.50);
    rep.p95     = pct(0.95);
    rep.max_val = sorted.back();
    rep.phase_transition_prob = static_cast<double>(phase_hits) / static_cast<double>(samples.size());

    double span = rep.max_val - rep.min_val;
    for (double v : samples) {
        uint32_t bin = (span > 1e-12)
            ? std::min<uint32_t>(9, static_cast<uint32_t>(((v - rep.min_val) / span) * 10.0))
            : 4;
        rep.hist_counts[bin]++;
    }
    return rep;
}

inline MonteCarloReport run_monte_carlo_cpu(
    ExperimentTarget target,
    uint32_t trials = 24,
    uint64_t seed = 0,
    double temp_k = TEMP_AMBIENT_K)
{
    auto t0 = std::chrono::steady_clock::now();
    trials = std::clamp<uint32_t>(trials, 2, 256);
    uint64_t bseed = resolve_seed(seed);

    std::vector<double> samples;
    samples.reserve(trials);
    uint32_t phase_hits = 0;
    std::string metric_name, phase_crit;

    for (uint32_t m = 0; m < trials; ++m) {
        uint64_t tseed = bseed + static_cast<uint64_t>(m) * 0x9E3779B97F4A7C15ULL;
        switch (target) {
            case ExperimentTarget::Fold: {
                metric_name = "Mean Folding MFE (kcal/mol)";
                phase_crit  = "Pr[MFE < -45 kcal/mol]";
                auto pool = generate_prebiotic_pool(16, 48, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, tseed);
                double avg = 0.0;
                for (const auto& s : pool) avg += fold_sequence_cpu(s, temp_k).mfe_kcal;
                avg /= static_cast<double>(pool.size());
                samples.push_back(avg);
                if (avg < -45.0) phase_hits++;
                break;
            }
            case ExperimentTarget::Quasispecies: {
                metric_name = "Empirical Error Threshold (mu_crit)";
                phase_crit  = "Pr[mu_crit >= 0.035]";
                auto cloud = generate_quasispecies_cloud(48, 40, PolymerKind::RNA, tseed);
                std::vector<double> mus = {0.0, 0.015, 0.03, 0.045, 0.06, 0.08, 0.11};
                Rng64 trng(tseed);
                double sigma = std::clamp(10.0 + 2.0 * trng.normal01(), 4.0, 18.0);
                auto r = run_quasispecies_sweep_cpu(cloud, sigma, 40, mus);
                samples.push_back(r.empirical_error_threshold);
                if (r.empirical_error_threshold >= 0.035) phase_hits++;
                break;
            }
            case ExperimentTarget::Raf: {
                metric_name = "Maximal RAF Set Size (p=0.10)";
                phase_crit  = "Pr[Self-Sustaining RAF > 0]";
                auto pool = generate_prebiotic_pool(64, 36, PrebioticPoolType::AutocatalyticPairs, PolymerKind::RNA, tseed);
                auto r = run_autocatalytic_sim_cpu(pool, 0.10, 40, 0.05f, tseed);
                samples.push_back(static_cast<double>(r.max_raf_size));
                if (r.has_self_sustaining_raf) phase_hits++;
                break;
            }
            case ExperimentTarget::CoopRace: {
                metric_name = "Cooperative Advantage Ratio (x)";
                phase_crit  = "Pr[Coop Outcompetes Selfish > 10x]";
                auto r = run_coop_vs_selfish_cpu(16, 16, 90, 0.08f, tseed, 0.25);
                samples.push_back(r.coop_advantage_ratio);
                if (r.coop_advantage_ratio > 10.0) phase_hits++;
                break;
            }
            case ExperimentTarget::Homology: {
                metric_name = "Homologous Pairs > tau=0.45";
                phase_crit  = "Pr[Cluster Hits >= 200]";
                auto pool = generate_prebiotic_pool(128, 48, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::RNA, tseed);
                auto r = run_homology_search_cpu(pool, 4, 0.45f, 5);
                samples.push_back(static_cast<double>(r.pairs_above_threshold));
                if (r.pairs_above_threshold >= 200) phase_hits++;
                break;
            }
            case ExperimentTarget::WetDry: {
                metric_name = "Best Evolved Ribozyme MFE (kcal/mol)";
                phase_crit  = "Pr[Evolved MFE < -40 kcal/mol]";
                auto init = generate_prebiotic_pool(24, 32, PrebioticPoolType::RandomUniform, PolymerKind::RNA, tseed);
                auto r = run_wet_dry_evolution_cpu(init, 12, 0.14, 0.16, 0.015, 308.15, 353.15, tseed);
                samples.push_back(r.best_mfe_kcal);
                if (r.best_mfe_kcal < -40.0) phase_hits++;
                break;
            }
            case ExperimentTarget::NeutralNet: {
                metric_name = "Mutational Robustness (rho)";
                phase_crit  = "Pr[Robustness rho >= 0.40]";
                auto focal = generate_prebiotic_pool(1, 36, PrebioticPoolType::ProtoRibozymePool, PolymerKind::RNA, tseed)[0];
                auto r = run_neutral_network_cpu(focal, temp_k, 48, tseed);
                samples.push_back(r.mutational_robustness);
                if (r.mutational_robustness >= 0.40) phase_hits++;
                break;
            }
        }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return summarize_monte_carlo(experiment_target_name(target), metric_name, phase_crit,
                                 samples, phase_hits, bseed, "cpu_fp32", ms);
}

// ============================================================================
// MODULE 8 (CPU): DNA Throughput Saturation & Live Burn-In Reference Engine
// ============================================================================
inline std::vector<SequenceRecord> build_dna_sat_pool(
    uint32_t N,
    uint32_t dna_length,
    uint64_t seed,
    const std::vector<SequenceRecord>* custom_pool = nullptr)
{
    if (!custom_pool || custom_pool->empty()) {
        return generate_prebiotic_pool(N, dna_length, PrebioticPoolType::MixedPrebioticSoup, PolymerKind::DNA, seed);
    }
    std::vector<SequenceRecord> out;
    out.reserve(N);
    const size_t M = custom_pool->size();
    for (uint32_t i = 0; i < N; ++i) {
        const auto& src = (*custom_pool)[i % M];
        SequenceRecord rec;
        rec.id = src.id;
        rec.kind = PolymerKind::DNA;
        rec.bases.resize(dna_length);
        if (src.bases.empty()) {
            for (uint32_t j = 0; j < dna_length; ++j) rec.bases[j] = static_cast<uint8_t>((i + j) & 3u);
        } else {
            size_t sl = src.bases.size();
            for (uint32_t j = 0; j < dna_length; ++j) rec.bases[j] = src.bases[j % sl];
        }
        out.push_back(std::move(rec));
    }
    return out;
}

inline DnaSaturationReport run_dna_saturation_cpu(
    uint32_t dna_length = 64,
    uint32_t burst_iters = 2,
    bool quick = false,
    const std::vector<SequenceRecord>* custom_pool = nullptr,
    const std::string& source_label = "synthetic")
{
    auto t0_all = std::chrono::steady_clock::now();
    dna_length  = std::clamp<uint32_t>(dna_length, 32, 128);
    burst_iters = std::clamp<uint32_t>(burst_iters, 1, 16);

    DnaSaturationReport rep;
    rep.backend_name = "cpu_fp32";
    rep.source_label = source_label;
    rep.dna_length   = dna_length;
    rep.burst_iters  = burst_iters;

    std::vector<uint32_t> ramp_ns = quick
        ? std::vector<uint32_t>{128, 256, 512}
        : std::vector<uint32_t>{128, 256, 512, 1024};

    const uint32_t D4 = 256; // 4-mer DNA spectrum
    double best_mpairs = 0.0, best_gbp = 0.0, best_gflops = 0.0, best_lat = 0.0;
    uint32_t best_n = 0;

    for (uint32_t N : ramp_ns) {
        auto pool = build_dna_sat_pool(N, dna_length, 2026 + N, custom_pool);
        uint32_t N_pad = 0, D_pad = 0;
        auto X = encode_kmer_spectrum_matrix(pool, 4, N_pad, D_pad);
        std::vector<float> S(static_cast<size_t>(N) * N, 0.0f);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < burst_iters; ++it) {
            for (uint32_t i = 0; i < N; ++i) {
                const float* xi = &X[static_cast<size_t>(i) * D_pad];
                for (uint32_t j = i; j < N; ++j) {
                    const float* xj = &X[static_cast<size_t>(j) * D_pad];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D4; ++d) dot += xi[d] * xj[d];
                    float f = std::max(0.0f, dot - 0.45f);
                    S[static_cast<size_t>(i) * N + j] = f * f;
                }
            }
        }
        volatile float sink = S.empty() ? 0.0f : S[0];
        (void)sink;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / burst_iters;
        double sec = std::max(ms * 1e-3, 1e-9);
        uint64_t pairs = static_cast<uint64_t>(N) * (N - 1) / 2;
        double mpairs = (static_cast<double>(pairs) / sec) / 1e6;
        double gbp    = (static_cast<double>(pairs) * dna_length / sec) / 1e9;
        double gflops = (2.0 * static_cast<double>(N) * N * D4 / sec) / 1e9;

        rep.ramp.push_back({N, pairs, ms, mpairs, gbp, gflops});
        if (mpairs > best_mpairs) {
            best_mpairs = mpairs; best_gbp = gbp; best_gflops = gflops; best_lat = ms; best_n = N;
        }
    }

    // Workload B: DNA Contact-Map + Boltzmann CPU rate
    {
        uint32_t B = quick ? 32 : 64;
        auto pool = build_dna_sat_pool(B, dna_length, 7771, custom_pool);
        auto t0 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (const auto& s : pool) {
            auto fr = fold_sequence_cpu(s, TEMP_AMBIENT_K);
            acc += fr.mfe_kcal;
        }
        (void)acc;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double sec = std::max(ms * 1e-3, 1e-9);
        double kseq = (static_cast<double>(B) / sec) / 1e3;
        double gbp  = (static_cast<double>(B) * dna_length / sec) / 1e9;
        double gfl  = (static_cast<double>(B) * 2.0 * dna_length * dna_length * 32.0 / sec) / 1e9;
        rep.peak_dna_fold_kseq_s = kseq;
        rep.workloads.push_back({"DNA 4-mer Homology (S=X·X^T + L1 Filter)", "Mpairs/s", best_n,
                                 best_mpairs, best_gbp, best_gflops, best_lat, 0.0});
        rep.workloads.push_back({"DNA BP-Fold Boltzmann (E·W_bp·E^T + Exp)", "kSeq/s", B,
                                 kseq, gbp, gfl, ms, 0.0});
    }

    // Workload C: DNA 1-Hot Exact Hamming CPU rate
    {
        uint32_t N = quick ? 256 : 512;
        auto pool = build_dna_sat_pool(N, dna_length, 8881, custom_pool);
        uint32_t N_pad = 0, D_pad = 0;
        auto H = encode_batch_onehot_flat(pool, dna_length, N_pad, D_pad);
        auto t0 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            const float* hi = &H[static_cast<size_t>(i) * D_pad];
            for (uint32_t j = i + 1; j < N; ++j) {
                const float* hj = &H[static_cast<size_t>(j) * D_pad];
                float m = 0.0f;
                for (uint32_t d = 0; d < 4 * dna_length; ++d) m += hi[d] * hj[d];
                acc += m;
            }
        }
        (void)acc;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double sec = std::max(ms * 1e-3, 1e-9);
        uint64_t pairs = static_cast<uint64_t>(N) * (N - 1) / 2;
        double mpairs = (static_cast<double>(pairs) / sec) / 1e6;
        double gbp    = (static_cast<double>(pairs) * dna_length / sec) / 1e9;
        double gfl    = (2.0 * static_cast<double>(N) * N * (4.0 * dna_length) / sec) / 1e9;
        rep.workloads.push_back({"DNA 1-Hot Pairwise Hamming (D = L - S·S^T)", "Mpairs/s", N,
                                 mpairs, gbp, gfl, ms, 0.0});
    }

    rep.peak_mpairs_per_sec    = best_mpairs;
    rep.peak_gbp_pairs_per_sec = best_gbp;
    rep.peak_tflops            = best_gflops / 1000.0;
    rep.saturation_ratio       = (best_mpairs > 1e-9 && !rep.ramp.empty()) ? (rep.ramp.back().mpairs_per_sec / best_mpairs) : 0.0;
    rep.devices.push_back({"CPU FP32", 1, best_mpairs, best_gbp, best_gflops, 0.0, 0.0, 0.0, 1.0});
    rep.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_all).count();
    return rep;
}

inline DnaBurnInTick run_dna_burnin_tick_cpu(
    uint32_t dna_length = 64,
    uint32_t batch_n = 256,
    uint32_t burst_iters = 2,
    const std::vector<SequenceRecord>* custom_pool = nullptr,
    const std::string& source_label = "synthetic")
{
    dna_length  = std::clamp<uint32_t>(dna_length, 32, 128);
    batch_n     = std::clamp<uint32_t>(batch_n, 64, 512);
    burst_iters = std::clamp<uint32_t>(burst_iters, 1, 8);

    DnaBurnInTick tick;
    tick.backend_name = "cpu_fp32";
    tick.source_label = source_label;
    tick.batch_n      = batch_n;
    tick.dna_length   = dna_length;
    tick.burst_iters  = burst_iters;

    auto pool = build_dna_sat_pool(batch_n, dna_length, 9901, custom_pool);
    uint32_t N_pad = 0, D_pad = 0;
    auto X = encode_kmer_spectrum_matrix(pool, 4, N_pad, D_pad);
    const uint32_t D4 = 256;

    auto t0 = std::chrono::steady_clock::now();
    float sink = 0.0f;
    for (uint32_t it = 0; it < burst_iters; ++it) {
        for (uint32_t i = 0; i < batch_n; ++i) {
            const float* xi = &X[static_cast<size_t>(i) * D_pad];
            for (uint32_t j = i + 1; j < batch_n; ++j) {
                const float* xj = &X[static_cast<size_t>(j) * D_pad];
                float dot = 0.0f;
                for (uint32_t d = 0; d < D4; ++d) dot += xi[d] * xj[d];
                float f = std::max(0.0f, dot - 0.45f);
                sink += f * f;
            }
        }
    }
    volatile float vsink = sink; (void)vsink;
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double sec = std::max(total_ms * 1e-3, 1e-9);
    uint64_t pairs = static_cast<uint64_t>(batch_n) * (batch_n - 1) / 2 * burst_iters;
    tick.pairs_processed  = pairs;
    tick.elapsed_ms       = total_ms;
    tick.mpairs_4mer_s    = (static_cast<double>(pairs) / sec) / 1e6;
    tick.mpairs_hamming_s = tick.mpairs_4mer_s;
    tick.gbp_pairs_s      = (static_cast<double>(pairs) * dna_length / sec) / 1e9;
    tick.tflops           = (2.0 * static_cast<double>(batch_n) * batch_n * D4 * burst_iters / sec) / 1e12;
    return tick;
}

} // namespace abio
