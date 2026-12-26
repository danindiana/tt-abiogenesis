// ============================================================================
// tt-abiogenesis — Kernel #6: Fused L1 2D 5-Point MatMul-Halo Gray-Scott RD
//   TRISC Compute Kernel (HiFi4, 8 Contiguous CBs CB0..CB7, 32 Fused Ops!)
//
// Computes exact periodic 2D 5-point Laplacian via 6 Tensix FPU MatMuls per field:
//   lap(X) = D1@X_c + X_c@D1 + E_top@X_N + E_bot@X_S + X_W@E_bot + X_E@E_top
// and fuses the full prebiotic Gray-Scott Turing-pattern PDE update in L1 SRAM:
//   U_next = clamp(U*(1 - dt*F)     + dt*F + dt*Du*lap(U) - dt*U*V^2, 0, 1)
//   V_next = clamp(V*(1 - dt*(F+k))        + dt*Dv*lap(V) + dt*U*V^2, 0, 1)
//
// Sync Discipline:
//   - mm_init() called ONCE outside the loop; ONLY *_init_short calls inside!
//   - Only TWO tile_regs_acquire() blocks per tile for all 32 fused operations!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/negative.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles          = get_arg_val<uint32_t>(0);
    const uint32_t dt_du_bits         = get_arg_val<uint32_t>(1); // dt * Du
    const uint32_t dt_dv_bits         = get_arg_val<uint32_t>(2); // dt * Dv
    const uint32_t dt_bits            = get_arg_val<uint32_t>(3); // dt
    const uint32_t dt_f_bits          = get_arg_val<uint32_t>(4); // dt * F
    const uint32_t one_minus_dtf_bits = get_arg_val<uint32_t>(5); // 1.0f - dt * F
    const uint32_t one_minus_dtfk_bits= get_arg_val<uint32_t>(6); // 1.0f - dt * (F + k)
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_u     = tt::CBIndex::c_0; // 5-tile U neighborhood [U_c, U_N, U_S, U_W, U_E]
    constexpr uint32_t cb_v     = tt::CBIndex::c_1; // 5-tile V neighborhood [V_c, V_N, V_S, V_W, V_E]
    constexpr uint32_t cb_sten  = tt::CBIndex::c_2; // Persistent 3-tile L1 stencil pack [D1, E_top, E_bot]
    constexpr uint32_t cb_lapu  = tt::CBIndex::c_3; // L1 scratch: dt * Du * lap(U)
    constexpr uint32_t cb_lapv  = tt::CBIndex::c_4; // L1 scratch: dt * Dv * lap(V)
    constexpr uint32_t cb_uvv   = tt::CBIndex::c_5; // L1 scratch: dt * U * V^2
    constexpr uint32_t cb_u_out = tt::CBIndex::c_6; // Output U_next -> BRISC DRAM
    constexpr uint32_t cb_v_out = tt::CBIndex::c_7; // Output V_next -> NCRISC DRAM
    constexpr uint32_t ONE_BITS = 0x3F800000u;      // 1.0f

    cb_wait_front(cb_sten, 3u);
    mm_init(cb_sten, cb_u, cb_u_out);

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        cb_wait_front(cb_u, 5u);
        cb_wait_front(cb_v, 5u);

        // ====================================================================
        // PASS A: Compute dt*Du*lap(U) [DST0], dt*Dv*lap(V) [DST1], dt*U*V^2 [DST2]
        // ====================================================================
        cb_reserve_back(cb_lapu, 1u);
        cb_reserve_back(cb_lapv, 1u);
        cb_reserve_back(cb_uvv,  1u);
        tile_regs_acquire();

        // 1. Exact 2D 5-point Laplacian of U -> DST[0] (6 Tensix MatMuls)
        mm_init_short(cb_sten, cb_u);
        matmul_tiles(cb_sten, cb_u, 0, 0, 0, false); // D1    @ U_c
        matmul_tiles(cb_sten, cb_u, 1, 1, 0, false); // E_top @ U_N
        matmul_tiles(cb_sten, cb_u, 2, 2, 0, false); // E_bot @ U_S
        mm_init_short(cb_u, cb_sten);
        matmul_tiles(cb_u, cb_sten, 0, 0, 0, false); // U_c   @ D1
        matmul_tiles(cb_u, cb_sten, 3, 2, 0, false); // U_W   @ E_bot
        matmul_tiles(cb_u, cb_sten, 4, 1, 0, false); // U_E   @ E_top

        // 2. Exact 2D 5-point Laplacian of V -> DST[1] (6 Tensix MatMuls)
        mm_init_short(cb_sten, cb_v);
        matmul_tiles(cb_sten, cb_v, 0, 0, 1, false); // D1    @ V_c
        matmul_tiles(cb_sten, cb_v, 1, 1, 1, false); // E_top @ V_N
        matmul_tiles(cb_sten, cb_v, 2, 2, 1, false); // E_bot @ V_S
        mm_init_short(cb_v, cb_sten);
        matmul_tiles(cb_v, cb_sten, 0, 0, 1, false); // V_c   @ D1
        matmul_tiles(cb_v, cb_sten, 3, 2, 1, false); // V_W   @ E_bot
        matmul_tiles(cb_v, cb_sten, 4, 1, 1, false); // V_E   @ E_top

        // 3. Autocatalytic reaction rate U_c * V_c^2 -> DST[2]
        copy_tile_to_dst_init_short(cb_v);
        copy_tile(cb_v, 0, 2);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_v);
        binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_v, 0, 2);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u);
        binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u, 0, 2);

        // 4. Scale all three DST accumulators by dt*Du, dt*Dv, dt in one SFPU pass
        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt_du_bits);
        mul_unary_tile(1, dt_dv_bits);
        mul_unary_tile(2, dt_bits);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_lapu);
        pack_tile(1, cb_lapv);
        pack_tile(2, cb_uvv);
        tile_regs_release();

        cb_push_back(cb_lapu, 1u);
        cb_push_back(cb_lapv, 1u);
        cb_push_back(cb_uvv,  1u);

        // ====================================================================
        // PASS B: Fused Gray-Scott Time-Step + Exact [0, 1] Clamp -> CB6 & CB7
        // ====================================================================
        cb_wait_front(cb_lapu, 1u);
        cb_wait_front(cb_lapv, 1u);
        cb_wait_front(cb_uvv,  1u);
        cb_reserve_back(cb_u_out, 1u);
        cb_reserve_back(cb_v_out, 1u);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_u);
        copy_tile(cb_u, 0, 0);
        copy_tile_to_dst_init_short(cb_v);
        copy_tile(cb_v, 0, 1);

        binop_with_scalar_tile_init();
        mul_unary_tile(0, one_minus_dtf_bits);
        add_unary_tile(0, dt_f_bits);
        mul_unary_tile(1, one_minus_dtfk_bits);

        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lapu);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lapu, 0, 0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lapv);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lapv, 0, 1);

        binary_dest_reuse_tiles_init<ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_uvv);
        binary_dest_reuse_tiles<ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_uvv, 0, 0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_uvv);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_uvv, 0, 1);

        // Exact [0, 1] physical concentration clamp in DST: 1 - relu(1 - relu(x))
        relu_tile_init();
        relu_tile(0);
        relu_tile(1);
        binop_with_scalar_tile_init();
        sub_unary_tile(0, ONE_BITS);
        sub_unary_tile(1, ONE_BITS);
        negative_tile_init();
        negative_tile(0);
        negative_tile(1);
        relu_tile_init();
        relu_tile(0);
        relu_tile(1);
        negative_tile_init();
        negative_tile(0);
        negative_tile(1);
        binop_with_scalar_tile_init();
        add_unary_tile(0, ONE_BITS);
        add_unary_tile(1, ONE_BITS);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_u_out);
        pack_tile(1, cb_v_out);
        tile_regs_release();

        cb_pop_front(cb_lapu, 1u);
        cb_pop_front(cb_lapv, 1u);
        cb_pop_front(cb_uvv,  1u);
        cb_pop_front(cb_u, 5u);
        cb_pop_front(cb_v, 5u);
        cb_push_back(cb_u_out, 1u);
        cb_push_back(cb_v_out, 1u);
    }

    cb_pop_front(cb_sten, 3u);
}
} // namespace NAMESPACE
