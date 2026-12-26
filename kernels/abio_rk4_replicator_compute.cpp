// ============================================================================
// tt-abiogenesis — Kernel #7: Single-Pass Fused L1 4th-Order Runge-Kutta (RK4)
//   Nonlinear Prebiotic Autocatalytic Replicator ODE Integrator (TRISC / HiFi4)
//
// Integrates dx/dt = f(x) = r*x*(1 - x) - d*x + s = x*((r - d) - r*x) + s
// using exact 4-stage classical RK4 completely inside Tensix L1 SRAM across
// 8 contiguous CBs (CB0..CB7, 39 fused ops, ZERO DRAM intermediates!):
//   a  = r - d
//   k1 = f(x);                 x1 = x + (dt/2)*k1;  acc = x + (dt/6)*k1
//   k2 = f(x1);                x2 = x + (dt/2)*k2;  acc += (dt/3)*k2
//   k3 = f(x2);                x3 = x + dt*k3;      acc += (dt/3)*k3
//   k4 = f(x3);                x_next = clamp(acc + (dt/6)*k4, 0, 1) -> CB7
//
// Each stage evaluates f(y) = y*(a - r*y) + s completely inside DST via
// 5-op zero-spill DEST_TO_SRCA chaining!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/negative.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    const uint32_t dt_bits    = get_arg_val<uint32_t>(1); // dt
    const uint32_t dt2_bits   = get_arg_val<uint32_t>(2); // dt / 2.0f
    const uint32_t dt3_bits   = get_arg_val<uint32_t>(3); // dt / 3.0f
    const uint32_t dt6_bits   = get_arg_val<uint32_t>(4); // dt / 6.0f
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_x      = tt::CBIndex::c_0; // Initial concentration X [4]
    constexpr uint32_t cb_r      = tt::CBIndex::c_1; // Autocatalytic growth R [4]
    constexpr uint32_t cb_d      = tt::CBIndex::c_2; // Hydrolysis decay D [4]
    constexpr uint32_t cb_s      = tt::CBIndex::c_3; // Monomer synthesis influx S [4]
    constexpr uint32_t cb_a      = tt::CBIndex::c_4; // L1 scratch: A = R - D [2]
    constexpr uint32_t cb_xstage = tt::CBIndex::c_5; // L1 scratch: x1 -> x2 -> x3 [2]
    constexpr uint32_t cb_acc    = tt::CBIndex::c_6; // L1 scratch: running RK4 sum [2]
    constexpr uint32_t cb_out    = tt::CBIndex::c_7; // Output clamped X_next -> DRAM [4]
    constexpr uint32_t ONE_BITS  = 0x3F800000u;      // 1.0f

    // Evaluate f(y) = y * (A - R * y) + S into both DST[0] and DST[1] (zero L1 spills!)
    auto eval_rhs_dual = [&](uint32_t cb_y) {
        mul_tiles_init(cb_r, cb_y);
        mul_tiles(cb_r, cb_y, 0, 0, 0);
        mul_tiles(cb_r, cb_y, 0, 0, 1);
        negative_tile_init();
        negative_tile(0);
        negative_tile(1);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a, 0, 0);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a, 0, 1);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_y);
        binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_y, 0, 0);
        binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_y, 0, 1);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s, 0, 0);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s, 0, 1);
    };

    binary_op_init_common(cb_r, cb_d, cb_out);

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        cb_wait_front(cb_x, 1u);
        cb_wait_front(cb_r, 1u);
        cb_wait_front(cb_d, 1u);
        cb_wait_front(cb_s, 1u);

        // 0. A = R - D -> CB4
        cb_reserve_back(cb_a, 1u);
        sub_tiles_init(cb_r, cb_d);
        tile_regs_acquire();
        sub_tiles(cb_r, cb_d, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_a);
        tile_regs_release();
        cb_pop_front(cb_d, 1u);
        cb_push_back(cb_a, 1u);

        cb_wait_front(cb_a, 1u);

        // 1. RK4 Stage 1: k1 = f(X) -> x1 = X + (dt/2)*k1 [CB5], acc = X + (dt/6)*k1 [CB6]
        cb_reserve_back(cb_xstage, 1u);
        cb_reserve_back(cb_acc,    1u);
        tile_regs_acquire();
        eval_rhs_dual(cb_x);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt2_bits);
        mul_unary_tile(1, dt6_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, 0, 0);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_xstage);
        pack_tile(1, cb_acc);
        tile_regs_release();
        cb_push_back(cb_xstage, 1u);
        cb_push_back(cb_acc,    1u);

        // 2. RK4 Stage 2: k2 = f(x1) -> x2 = X + (dt/2)*k2 [CB5], acc += (dt/3)*k2 [CB6]
        cb_wait_front(cb_xstage, 1u);
        cb_wait_front(cb_acc,    1u);
        tile_regs_acquire();
        eval_rhs_dual(cb_xstage);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt2_bits);
        mul_unary_tile(1, dt3_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, 0, 0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc, 0, 1);
        tile_regs_commit();
        cb_pop_front(cb_xstage, 1u);
        cb_pop_front(cb_acc,    1u);
        cb_reserve_back(cb_xstage, 1u);
        cb_reserve_back(cb_acc,    1u);
        tile_regs_wait();
        pack_tile(0, cb_xstage);
        pack_tile(1, cb_acc);
        tile_regs_release();
        cb_push_back(cb_xstage, 1u);
        cb_push_back(cb_acc,    1u);

        // 3. RK4 Stage 3: k3 = f(x2) -> x3 = X + dt*k3 [CB5], acc += (dt/3)*k3 [CB6]
        cb_wait_front(cb_xstage, 1u);
        cb_wait_front(cb_acc,    1u);
        tile_regs_acquire();
        eval_rhs_dual(cb_xstage);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt_bits);
        mul_unary_tile(1, dt3_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, 0, 0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc, 0, 1);
        tile_regs_commit();
        cb_pop_front(cb_xstage, 1u);
        cb_pop_front(cb_acc,    1u);
        cb_reserve_back(cb_xstage, 1u);
        cb_reserve_back(cb_acc,    1u);
        tile_regs_wait();
        pack_tile(0, cb_xstage);
        pack_tile(1, cb_acc);
        tile_regs_release();
        cb_push_back(cb_xstage, 1u);
        cb_push_back(cb_acc,    1u);

        // 4. RK4 Stage 4: k4 = f(x3) -> X_next = clamp(acc + (dt/6)*k4, 0, 1) -> CB7 (DRAM!)
        cb_wait_front(cb_xstage, 1u);
        cb_wait_front(cb_acc,    1u);
        cb_reserve_back(cb_out,  1u);
        tile_regs_acquire();
        mul_tiles_init(cb_r, cb_xstage);
        mul_tiles(cb_r, cb_xstage, 0, 0, 0);
        negative_tile_init();
        negative_tile(0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a, 0, 0);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_xstage);
        binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_xstage, 0, 0);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s, 0, 0);

        binop_with_scalar_tile_init();
        mul_unary_tile(0, dt6_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc);
        binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc, 0, 0);

        // Exact [0, 1] physical concentration clamp in DST
        relu_tile_init();
        relu_tile(0);
        binop_with_scalar_tile_init();
        sub_unary_tile(0, ONE_BITS);
        negative_tile_init();
        negative_tile(0);
        relu_tile_init();
        relu_tile(0);
        negative_tile_init();
        negative_tile(0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, ONE_BITS);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_xstage, 1u);
        cb_pop_front(cb_acc,    1u);
        cb_pop_front(cb_a,      1u);
        cb_pop_front(cb_x,      1u);
        cb_pop_front(cb_r,      1u);
        cb_pop_front(cb_s,      1u);
        cb_push_back(cb_out,    1u);
    }
}
} // namespace NAMESPACE
