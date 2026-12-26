// ============================================================================
// tt-abiogenesis — Custom RISC-V Compute Kernel (TRISC):
//   Single-Pass Fused L1 Wet-Dry Prebiotic Strand-Release & Thermal Fitness
//
// Fuses 17 separate operations into ONE Grayskull launch across 8 contiguous CBs
// (CB0..CB7) using DEST_TO_SRCA zero-spill chaining & HiFi4 precision:
//   Pass 1a: Scr1 = 0.55 * Paired
//   Pass 1b: Scr2 = (0.30 + 1.65 * Stab) + Scr1          (Base stability)
//   Pass 2 : Rel  = sigmoid((T_dry - Tm) * inv_width)    -> dual-pack CB6 & Scr1
//   Pass 3a: Scr2 = (0.80 + 0.40 * MfeProb) * Scr2       (Base * EnsSharp)
//   Pass 3b: Fit  = max(0.05, (0.35 + 0.65 * Rel) * Scr2) -> CB7 (DRAM!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/negative.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles     = get_arg_val<uint32_t>(0);
    const uint32_t tdry_bits     = get_arg_val<uint32_t>(1); // e.g. 80.0f (deg C)
    const uint32_t inv_w_bits    = get_arg_val<uint32_t>(2); // e.g. 1.0f / 6.0f
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_stab = tt::CBIndex::c_0;
    constexpr uint32_t cb_pair = tt::CBIndex::c_1;
    constexpr uint32_t cb_tm   = tt::CBIndex::c_2;
    constexpr uint32_t cb_mfe  = tt::CBIndex::c_3;
    constexpr uint32_t cb_scr1 = tt::CBIndex::c_4; // 8-tile L1 scratch
    constexpr uint32_t cb_scr2 = tt::CBIndex::c_5; // 8-tile L1 scratch
    constexpr uint32_t cb_rel  = tt::CBIndex::c_6; // Release -> DRAM
    constexpr uint32_t cb_fit  = tt::CBIndex::c_7; // Fitness -> DRAM
    constexpr uint32_t BLOCK   = 8u;

    constexpr uint32_t C_055   = 0x3F0CCCCDu; // 0.55f
    constexpr uint32_t C_165   = 0x3FD33333u; // 1.65f
    constexpr uint32_t C_030   = 0x3E99999Au; // 0.30f
    constexpr uint32_t C_040   = 0x3ECCCCCDu; // 0.40f
    constexpr uint32_t C_080   = 0x3F4CCCCDu; // 0.80f
    constexpr uint32_t C_065   = 0x3F266666u; // 0.65f
    constexpr uint32_t C_035   = 0x3EB33333u; // 0.35f
    constexpr uint32_t C_005   = 0x3D4CCCCDu; // 0.05f

    unary_op_init_common(cb_stab, cb_fit);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        // Pass 1a: Scr1 = 0.55 * Paired
        cb_wait_front(cb_pair, b);
        cb_reserve_back(cb_scr1, b);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_pair);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(cb_pair, j, j);
            mul_unary_tile(j, C_055);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scr1);
        tile_regs_release();
        cb_pop_front(cb_pair, b);
        cb_push_back(cb_scr1, b);

        // Pass 1b: Scr2 = (1.65 * Stab + 0.30) + Scr1 (DEST_TO_SRCA!)
        cb_wait_front(cb_stab, b);
        cb_wait_front(cb_scr1, b);
        cb_reserve_back(cb_scr2, b);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_stab);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(cb_stab, j, j);
            mul_unary_tile(j, C_165);
            add_unary_tile(j, C_030);
        }
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr1);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr1, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scr2);
        tile_regs_release();
        cb_pop_front(cb_stab, b);
        cb_pop_front(cb_scr1, b);
        cb_push_back(cb_scr2, b);

        // Pass 2: Rel = sigmoid((T_dry - Tm) * inv_width) -> dual-pack CB6 & Scr1!
        cb_wait_front(cb_tm, b);
        cb_reserve_back(cb_rel, b);
        cb_reserve_back(cb_scr1, b);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_tm);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_tm, j, j);
        negative_tile_init();
        for (uint32_t j = 0; j < b; ++j) negative_tile(j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            add_unary_tile(j, tdry_bits);
            mul_unary_tile(j, inv_w_bits);
        }
        sigmoid_tile_init();
        for (uint32_t j = 0; j < b; ++j) sigmoid_tile(j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) {
            pack_tile(j, cb_rel);
            pack_tile(j, cb_scr1);
        }
        tile_regs_release();
        cb_pop_front(cb_tm, b);
        cb_push_back(cb_rel, b);
        cb_push_back(cb_scr1, b);

        // Pass 3a: Scr2_new = (0.40 * MfeProb + 0.80) * Scr2 (reuse Scr2 via pop->reserve!)
        cb_wait_front(cb_mfe, b);
        cb_wait_front(cb_scr2, b);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_mfe);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(cb_mfe, j, j);
            mul_unary_tile(j, C_040);
            add_unary_tile(j, C_080);
        }
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr2);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr2, j, j);
        }
        tile_regs_commit();
        cb_pop_front(cb_mfe, b);
        cb_pop_front(cb_scr2, b);
        cb_reserve_back(cb_scr2, b);
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scr2);
        tile_regs_release();
        cb_push_back(cb_scr2, b);

        // Pass 3b: Fit = max(0.05, (0.65 * Rel + 0.35) * Scr2) -> CB7 (DRAM!)
        cb_wait_front(cb_scr1, b);
        cb_wait_front(cb_scr2, b);
        cb_reserve_back(cb_fit, b);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_scr1);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(cb_scr1, j, j);
            mul_unary_tile(j, C_065);
            add_unary_tile(j, C_035);
        }
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr2);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr2, j, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) sub_unary_tile(j, C_005);
        relu_tile_init();
        for (uint32_t j = 0; j < b; ++j) relu_tile(j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) add_unary_tile(j, C_005);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_fit);
        tile_regs_release();
        cb_pop_front(cb_scr1, b);
        cb_pop_front(cb_scr2, b);
        cb_push_back(cb_fit, b);
    }
}
} // namespace NAMESPACE
