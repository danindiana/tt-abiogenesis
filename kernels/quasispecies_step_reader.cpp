// ============================================================================
// Custom RISC-V Tensix Reader Kernel #2 v2: Batched Eigen Quasispecies Reader
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t qx_addr    = get_arg_val<uint32_t>(0);
    const uint32_t x_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_qx = tt::CBIndex::c_0;
    constexpr uint32_t cb_x  = tt::CBIndex::c_1;
    constexpr uint32_t BLOCK = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_qx);
    const DataFormat df       = get_dataformat(cb_qx);

    const InterleavedAddrGenFast<true> s_qx = {.bank_base_address = qx_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_x  = {.bank_base_address = x_addr,  .page_size = tile_bytes, .data_format = df};

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_reserve_back(cb_qx, b);
        cb_reserve_back(cb_x,  b);
        uint32_t l1_qx = get_write_ptr(cb_qx);
        uint32_t l1_x  = get_write_ptr(cb_x);
        for (uint32_t j = 0; j < b; ++j) {
            const uint32_t tid = start_tile + t + j;
            noc_async_read_tile(tid, s_qx, l1_qx);
            noc_async_read_tile(tid, s_x,  l1_x);
            l1_qx += tile_bytes;
            l1_x  += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_qx, b);
        cb_push_back(cb_x,  b);
    }
}
