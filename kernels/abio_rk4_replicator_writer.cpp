// ============================================================================
// tt-abiogenesis — Kernel #7: Single-Pass Fused L1 4th-Order Runge-Kutta (RK4)
//   NCRISC Dataflow (RISCV_1 / NOC_1): Streams hydrolysis decay D -> CB2 and
//   de-novo monomer synthesis S -> CB3 in parallel with BRISC!
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t d_addr     = get_arg_val<uint32_t>(0);
    const uint32_t s_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_d = tt::CBIndex::c_2;
    constexpr uint32_t cb_s = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_d);
    const DataFormat df = get_dataformat(cb_d);

    const InterleavedAddrGenFast<true> s_d = {.bank_base_address = d_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_s = {.bank_base_address = s_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t i = 0u; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_d, 1u);
        cb_reserve_back(cb_s, 1u);
        noc_async_read_tile(tid, s_d, get_write_ptr(cb_d));
        noc_async_read_tile(tid, s_s, get_write_ptr(cb_s));
        noc_async_read_barrier();
        cb_push_back(cb_d, 1u);
        cb_push_back(cb_s, 1u);
    }
}
