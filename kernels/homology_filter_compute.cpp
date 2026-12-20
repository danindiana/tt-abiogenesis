// ============================================================================
// Custom RISC-V Tensix Compute Kernel #4: Fused L1 Sequence Homology Filter
// Computes H_ij = (ReLU(S_ij - tau))^2 entirely in L1 SRAM (zero DRAM spill!)
// Contiguous CB0..CB2: CB0=S_in, CB1=Clipped(scratch), CB2=H_out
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
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t tau_bits  = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_s    = tt::CBIndex::c_0;
    constexpr uint32_t cb_clip = tt::CBIndex::c_1;
    constexpr uint32_t cb_out  = tt::CBIndex::c_2;

    binary_op_init_common(cb_clip, cb_clip, cb_out);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        // Stage 1: Clipped = ReLU(S - tau) -> CB1
        cb_wait_front(cb_s, 1);
        cb_reserve_back(cb_clip, 1);

        copy_tile_to_dst_init_short(cb_s);
        binop_with_scalar_tile_init();
        relu_tile_init();

        tile_regs_acquire();
        copy_tile(cb_s, 0, 0);
        sub_unary_tile(0, tau_bits);
        relu_tile(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_clip);
        tile_regs_release();

        cb_pop_front(cb_s, 1);
        cb_push_back(cb_clip, 1);

        // Stage 2: H_out = Clipped * Clipped -> CB2
        cb_wait_front(cb_clip, 1);
        cb_reserve_back(cb_out, 1);

        mul_tiles_init(cb_clip, cb_clip);
        tile_regs_acquire();
        mul_tiles(cb_clip, cb_clip, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_clip, 1);
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
