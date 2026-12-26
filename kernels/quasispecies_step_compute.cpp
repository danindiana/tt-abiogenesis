// ============================================================================
// Custom RISC-V Tensix Compute Kernel #2 v2: DEST_TO_SRCA Eigen Quasispecies
// Computes X_next = ReLU(QX * inv_mean_f - decay * X_prev) in 2 passes (4 CBs):
//   Pass 1 (BLOCK=8): CB2 = (-decay) * X_prev
//   Pass 2 (BLOCK=8): DST = QX * inv_mean_f -> DEST_TO_SRCA ELWADD(CB2) -> ReLU -> CB3
// Collapses 4 stages / 3 scratch CBs -> 2 stages / 1 scratch CB (16x fewer barriers!)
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
    const uint32_t num_tiles      = get_arg_val<uint32_t>(0);
    const uint32_t invf_bits      = get_arg_val<uint32_t>(1);
    const uint32_t decay_bits     = get_arg_val<uint32_t>(2);
    const uint32_t neg_decay_bits = decay_bits ^ 0x80000000u;

    constexpr uint32_t cb_qx  = tt::CBIndex::c_0;
    constexpr uint32_t cb_x   = tt::CBIndex::c_1;
    constexpr uint32_t cb_dec = tt::CBIndex::c_2; // Single L1 scratch CB: -decay * X_prev
    constexpr uint32_t cb_out = tt::CBIndex::c_3; // Contiguous CB0..CB3!
    constexpr uint32_t BLOCK  = 8u;

    unary_op_init_common(cb_x, cb_out);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        // Pass 1: DecayedX = (-decay) * X_prev -> CB2
        cb_wait_front(cb_x, b);
        cb_reserve_back(cb_dec, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_x);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_x, j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) mul_unary_tile(j, neg_decay_bits);
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_dec);
        tile_regs_release();

        cb_pop_front(cb_x, b);
        cb_push_back(cb_dec, b);

        // Pass 2: X_next = ReLU(QX * inv_mean_f + (-decay * X_prev)) -> CB3
        cb_wait_front(cb_qx,  b);
        cb_wait_front(cb_dec, b);
        cb_reserve_back(cb_out, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_qx);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_qx, j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) mul_unary_tile(j, invf_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_dec);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_dec, j, j);
        }
        relu_tile_init();
        for (uint32_t j = 0; j < b; ++j) relu_tile(j);
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_out);
        tile_regs_release();

        cb_pop_front(cb_qx,  b);
        cb_pop_front(cb_dec, b);
        cb_push_back(cb_out, b);
    }
}
} // namespace NAMESPACE
