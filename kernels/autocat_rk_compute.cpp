// ============================================================================
// Custom RISC-V Tensix Compute Kernel #3: Fused L1 Kauffman Autocatalytic ODE
// Numerically stabilized (cancellation-free) BF16 formulation:
//   J_net  = J - eff_decay
//   Rate   = Phi + J_net * C
//   DeltaC = dt * Rate
//   C_next = ReLU(C + DeltaC)
// Eliminates catastrophic BF16 cancellation in (1 - dt * eff_decay) * C!
// Contiguous CB0..CB7:
//   CB0=C, CB1=J, CB2=Phi, CB3=Scratch(J_net / Sum), CB4=JnetC,
//   CB5=Rate(Phi+JnetC), CB6=DeltaC(dt*Rate), CB7=C_next(out)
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
    const uint32_t decay_bits = get_arg_val<uint32_t>(2); // eff_decay (NOT 1 - dt*eff_decay!)

    constexpr uint32_t cb_c     = tt::CBIndex::c_0;
    constexpr uint32_t cb_j     = tt::CBIndex::c_1;
    constexpr uint32_t cb_phi   = tt::CBIndex::c_2;
    constexpr uint32_t cb_jnet  = tt::CBIndex::c_3;
    constexpr uint32_t cb_jc    = tt::CBIndex::c_4;
    constexpr uint32_t cb_rate  = tt::CBIndex::c_5;
    constexpr uint32_t cb_dc    = tt::CBIndex::c_6;
    constexpr uint32_t cb_out   = tt::CBIndex::c_7;

    binary_op_init_common(cb_c, cb_j, cb_out);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        // Stage 1: J_net = J - eff_decay -> CB3 (avoids cancellation around 1.0!)
        cb_wait_front(cb_j, 1);
        cb_reserve_back(cb_jnet, 1);

        copy_tile_to_dst_init_short(cb_j);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        copy_tile(cb_j, 0, 0);
        sub_unary_tile(0, decay_bits);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_jnet);
        tile_regs_release();

        cb_pop_front(cb_j, 1);
        cb_push_back(cb_jnet, 1);

        // Stage 2: JnetC = J_net * C -> CB4 (keep CB0 for Stage 5!)
        cb_wait_front(cb_jnet, 1);
        cb_wait_front(cb_c, 1);
        cb_reserve_back(cb_jc, 1);

        mul_tiles_init(cb_jnet, cb_c);
        tile_regs_acquire();
        mul_tiles(cb_jnet, cb_c, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_jc);
        tile_regs_release();

        cb_pop_front(cb_jnet, 1);
        cb_push_back(cb_jc, 1);

        // Stage 3: Rate = Phi + JnetC -> CB5
        cb_wait_front(cb_phi, 1);
        cb_wait_front(cb_jc, 1);
        cb_reserve_back(cb_rate, 1);

        add_tiles_init(cb_phi, cb_jc);
        tile_regs_acquire();
        add_tiles(cb_phi, cb_jc, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_rate);
        tile_regs_release();

        cb_pop_front(cb_phi, 1);
        cb_pop_front(cb_jc, 1);
        cb_push_back(cb_rate, 1);

        // Stage 4: DeltaC = dt * Rate -> CB6
        cb_wait_front(cb_rate, 1);
        cb_reserve_back(cb_dc, 1);

        copy_tile_to_dst_init_short(cb_rate);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        copy_tile(cb_rate, 0, 0);
        mul_unary_tile(0, dt_bits);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_dc);
        tile_regs_release();

        cb_pop_front(cb_rate, 1);
        cb_push_back(cb_dc, 1);

        // Stage 5: Sum = C + DeltaC -> reuse CB3! (now pop CB0!)
        cb_wait_front(cb_dc, 1);
        cb_reserve_back(cb_jnet, 1);

        add_tiles_init(cb_c, cb_dc);
        tile_regs_acquire();
        add_tiles(cb_c, cb_dc, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_jnet);
        tile_regs_release();

        cb_pop_front(cb_c, 1);
        cb_pop_front(cb_dc, 1);
        cb_push_back(cb_jnet, 1);

        // Stage 6: C_next = ReLU(Sum) -> CB7
        cb_wait_front(cb_jnet, 1);
        cb_reserve_back(cb_out, 1);

        copy_tile_to_dst_init_short(cb_jnet);
        relu_tile_init();
        tile_regs_acquire();
        copy_tile(cb_jnet, 0, 0);
        relu_tile(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_jnet, 1);
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
