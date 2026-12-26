// ============================================================================
// Custom RISC-V Tensix Compute Kernel #1 v2: Zero-Spill DST-Resident Boltzmann
// Computes P_ij = exp(C_ij * beta_eff) * M_hairpin(i, j) in ONE SINGLE DST PASS!
//   - Contiguous CB0=C, CB1=M, CB2=P_out (ZERO scratch CB!)
//   - DEST_TO_SRCA ELWMUL + BLOCK=8 DST batching -> 16x fewer sync barriers!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#include "compute_kernel_api/eltwise_unary/exp.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t beta_bits = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_c   = tt::CBIndex::c_0;
    constexpr uint32_t cb_m   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_2;
    constexpr uint32_t BLOCK  = 8u;

    unary_op_init_common(cb_c, cb_out);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_wait_front(cb_c,   b);
        cb_wait_front(cb_m,   b);
        cb_reserve_back(cb_out, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_c);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_c, j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) mul_unary_tile(j, beta_bits);
        exp_tile_init<false>();
        for (uint32_t j = 0; j < b; ++j) exp_tile<false>(j);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m, j, j);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_out);
        tile_regs_release();

        cb_pop_front(cb_c,   b);
        cb_pop_front(cb_m,   b);
        cb_push_back(cb_out, b);
    }
}
} // namespace NAMESPACE
