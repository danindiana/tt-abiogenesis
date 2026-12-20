// ============================================================================
// Custom RISC-V Tensix Compute Kernel #1: Single-Pass Fused L1 Boltzmann Filter
// Computes P_ij = exp(C_ij * beta_eff) * M_hairpin(i, j) entirely in L1 SRAM!
// Contiguous CB0..CB3: CB0=C, CB1=M, CB2=ExpC(scratch), CB3=P_out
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

    constexpr uint32_t cb_c    = tt::CBIndex::c_0;
    constexpr uint32_t cb_m    = tt::CBIndex::c_1;
    constexpr uint32_t cb_expc = tt::CBIndex::c_2;
    constexpr uint32_t cb_out  = tt::CBIndex::c_3;

    binary_op_init_common(cb_c, cb_m, cb_out);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        // Stage 1: ExpC = exp(C * beta_eff) -> CB2
        cb_wait_front(cb_c, 1);
        cb_reserve_back(cb_expc, 1);

        copy_tile_to_dst_init_short(cb_c);
        binop_with_scalar_tile_init();
        exp_tile_init<false>();

        tile_regs_acquire();
        copy_tile(cb_c, 0, 0);
        mul_unary_tile(0, beta_bits);
        exp_tile<false>(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_expc);
        tile_regs_release();

        cb_pop_front(cb_c, 1);
        cb_push_back(cb_expc, 1);

        // Stage 2: P_out = ExpC * M_hairpin -> CB3
        cb_wait_front(cb_expc, 1);
        cb_wait_front(cb_m, 1);
        cb_reserve_back(cb_out, 1);

        mul_tiles_init(cb_expc, cb_m);
        tile_regs_acquire();
        mul_tiles(cb_expc, cb_m, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_expc, 1);
        cb_pop_front(cb_m, 1);
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
