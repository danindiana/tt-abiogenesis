// ============================================================================
// Custom RISC-V Tensix Compute Kernel #3 v2: SINGLE-PASS ZERO-SPILL Kauffman ODE
// Collapses ALL 6 STAGES and ALL 5 SCRATCH CBs into ONE SINGLE DST PASS!!
//   DST[j] = J                                      (copy_tile)
//   DST[j] = J - eff_decay                          (SFPU sub_unary_tile)
//   DST[j] = (J - eff_decay) * C                    (FPU DEST_TO_SRCA ELWMUL)
//   DST[j] = Phi + J_net * C                        (FPU DEST_TO_SRCA ELWADD)
//   DST[j] = dt * Rate                              (SFPU mul_unary_tile)
//   DST[j] = C + DeltaC                             (FPU DEST_TO_SRCA ELWADD)
//   DST[j] = ReLU(C + DeltaC)                       (SFPU relu_tile)
// Contiguous CB0=C, CB1=J, CB2=Phi, CB3=C_next (ZERO scratch CBs, 48x fewer barriers!)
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
    const uint32_t dt_bits    = get_arg_val<uint32_t>(1);
    const uint32_t decay_bits = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_c   = tt::CBIndex::c_0;
    constexpr uint32_t cb_j   = tt::CBIndex::c_1;
    constexpr uint32_t cb_phi = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_3; // Contiguous CB0..CB3, ZERO scratch!
    constexpr uint32_t BLOCK  = 8u;

    unary_op_init_common(cb_j, cb_out);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_wait_front(cb_c,   b);
        cb_wait_front(cb_j,   b);
        cb_wait_front(cb_phi, b);
        cb_reserve_back(cb_out, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_j);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_j, j, j);

        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) sub_unary_tile(j, decay_bits);

        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c, j, j);
        }

        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_phi);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_phi, j, j);
        }

        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) mul_unary_tile(j, dt_bits);

        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c, j, j);
        }

        relu_tile_init();
        for (uint32_t j = 0; j < b; ++j) relu_tile(j);
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_out);
        tile_regs_release();

        cb_pop_front(cb_c,   b);
        cb_pop_front(cb_j,   b);
        cb_pop_front(cb_phi, b);
        cb_push_back(cb_out, b);
    }
}
} // namespace NAMESPACE
