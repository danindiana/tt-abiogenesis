// ============================================================================
// tt-abiogenesis — Kernel #7: Single-Pass Fused L1 4th-Order Runge-Kutta (RK4)
//   Nonlinear Prebiotic Autocatalytic Replicator ODE Integrator
//   BRISC Dataflow (RISCV_0 / NOC_0): Streams X -> CB0, R -> CB1, writes X_next
//   from CB7 -> DRAM (balanced Dual-NoC with NCRISC reading D -> CB2, S -> CB3!).
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr     = get_arg_val<uint32_t>(0);
    const uint32_t r_addr     = get_arg_val<uint32_t>(1);
    const uint32_t out_addr   = get_arg_val<uint32_t>(2);
    const uint32_t start_tile = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(4);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_x   = tt::CBIndex::c_0;
    constexpr uint32_t cb_r   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_7;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const DataFormat df = get_dataformat(cb_x);

    const InterleavedAddrGenFast<true> s_x   = {.bank_base_address = x_addr,   .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_r   = {.bank_base_address = r_addr,   .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = out_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t i = 0u; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_x, 1u);
        cb_reserve_back(cb_r, 1u);
        noc_async_read_tile(tid, s_x, get_write_ptr(cb_x));
        noc_async_read_tile(tid, s_r, get_write_ptr(cb_r));

        if (i > 0u) {
            cb_wait_front(cb_out, 1u);
            noc_async_write_tile(tid - 1u, s_out, get_read_ptr(cb_out));
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1u);
        }

        noc_async_read_barrier();
        cb_push_back(cb_x, 1u);
        cb_push_back(cb_r, 1u);
    }

    cb_wait_front(cb_out, 1u);
    noc_async_write_tile(start_tile + num_tiles - 1u, s_out, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1u);
}
