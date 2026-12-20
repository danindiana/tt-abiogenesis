// ============================================================================
// Custom RISC-V Tensix Reader Kernel #1: Boltzmann Base-Pair Partition Filter
// Reads Base-Pair Affinity Contact Map C (CB0) and Hairpin Mask M (CB1)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t c_addr     = get_arg_val<uint32_t>(0);
    const uint32_t m_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_c = tt::CBIndex::c_0;
    constexpr uint32_t cb_m = tt::CBIndex::c_1;

    const uint32_t tile_bytes = get_tile_size(cb_c);
    const DataFormat df       = get_dataformat(cb_c);

    const InterleavedAddrGenFast<true> s_c = {
        .bank_base_address = c_addr, .page_size = tile_bytes, .data_format = df
    };
    const InterleavedAddrGenFast<true> s_m = {
        .bank_base_address = m_addr, .page_size = tile_bytes, .data_format = df
    };

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_c, 1);
        cb_reserve_back(cb_m, 1);
        noc_async_read_tile(tid, s_c, get_write_ptr(cb_c));
        noc_async_read_tile(tid, s_m, get_write_ptr(cb_m));
        noc_async_read_barrier();
        cb_push_back(cb_c, 1);
        cb_push_back(cb_m, 1);
    }
}
