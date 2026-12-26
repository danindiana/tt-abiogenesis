// ============================================================================
// Custom RISC-V Tensix Compute Kernel #4 v2: Single-Pass Zero-Spill Homology
// Computes H_ij = (ReLU(S_ij - tau))^2 in ONE SINGLE DST PASS via square_tile!
//   - Contiguous CB0=S_in, CB1=H_out (ZERO scratch CB!)
//   - Hoisted init + BLOCK=8 DST batching -> 16x fewer sync barriers!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#include "compute_kernel_api/eltwise_unary/relu.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t tau_bits  = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_s   = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_1; // Contiguous CB0..CB1, ZERO scratch!
    constexpr uint32_t BLOCK  = 8u;

    unary_op_init_common(cb_s, cb_out);
    copy_tile_to_dst_init_short(cb_s);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_wait_front(cb_s, b);
        cb_reserve_back(cb_out, b);

        tile_regs_acquire();
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_s, j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) sub_unary_tile(j, tau_bits);
        relu_tile_init();
        for (uint32_t j = 0; j < b; ++j) relu_tile(j);
        square_tile_init();
        for (uint32_t j = 0; j < b; ++j) square_tile(j);
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_out);
        tile_regs_release();

        cb_pop_front(cb_s, b);
        cb_push_back(cb_out, b);
    }
}
} // namespace NAMESPACE
