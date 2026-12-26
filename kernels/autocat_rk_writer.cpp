// ============================================================================
// Custom RISC-V Tensix Writer Kernel #3 v2: Pipelined Kauffman ODE Writer (CB3)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr   = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = tt::CBIndex::c_3;
    constexpr uint32_t BLOCK  = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat df       = get_dataformat(cb_out);
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = out_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_wait_front(cb_out, b);
        uint32_t l1_out = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_write_tile(start_tile + t + j, s_out, l1_out);
            l1_out += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, b);
    }
    noc_async_write_barrier();
}
