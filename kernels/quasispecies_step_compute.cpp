// ============================================================================
// Custom RISC-V Tensix Compute Kernel #2: Fused L1 Eigen Quasispecies Step
// Computes X_next = ReLU(QX * inv_mean_f - decay * X_prev) in L1 SRAM!
// Contiguous CB0..CB5:
//   CB0=QX, CB1=X_prev, CB2=ScaledQX, CB3=DecayedX, CB4=Diff, CB5=X_next
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#include "compute_kernel_api/eltwise_unary/relu.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    const uint32_t invf_bits  = get_arg_val<uint32_t>(1);
    const uint32_t decay_bits = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_qx     = tt::CBIndex::c_0;
    constexpr uint32_t cb_x      = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaled = tt::CBIndex::c_2;
    constexpr uint32_t cb_dec    = tt::CBIndex::c_3;
    constexpr uint32_t cb_diff   = tt::CBIndex::c_4;
    constexpr uint32_t cb_out    = tt::CBIndex::c_5;

    binary_op_init_common(cb_qx, cb_x, cb_out);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        // Stage 1: ScaledQX = QX * inv_mean_f -> CB2
        cb_wait_front(cb_qx, 1);
        cb_reserve_back(cb_scaled, 1);

        copy_tile_to_dst_init_short(cb_qx);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        copy_tile(cb_qx, 0, 0);
        mul_unary_tile(0, invf_bits);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_scaled);
        tile_regs_release();

        cb_pop_front(cb_qx, 1);
        cb_push_back(cb_scaled, 1);

        // Stage 2: DecayedX = X_prev * decay -> CB3
        cb_wait_front(cb_x, 1);
        cb_reserve_back(cb_dec, 1);

        copy_tile_to_dst_init_short(cb_x);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        copy_tile(cb_x, 0, 0);
        mul_unary_tile(0, decay_bits);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_dec);
        tile_regs_release();

        cb_pop_front(cb_x, 1);
        cb_push_back(cb_dec, 1);

        // Stage 3: Diff = ScaledQX - DecayedX -> CB4
        cb_wait_front(cb_scaled, 1);
        cb_wait_front(cb_dec, 1);
        cb_reserve_back(cb_diff, 1);

        sub_tiles_init(cb_scaled, cb_dec);
        tile_regs_acquire();
        sub_tiles(cb_scaled, cb_dec, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_diff);
        tile_regs_release();

        cb_pop_front(cb_scaled, 1);
        cb_pop_front(cb_dec, 1);
        cb_push_back(cb_diff, 1);

        // Stage 4: X_next = ReLU(Diff) -> CB5
        cb_wait_front(cb_diff, 1);
        cb_reserve_back(cb_out, 1);

        copy_tile_to_dst_init_short(cb_diff);
        relu_tile_init();
        tile_regs_acquire();
        copy_tile(cb_diff, 0, 0);
        relu_tile(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_diff, 1);
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
