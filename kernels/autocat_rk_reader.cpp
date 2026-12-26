// ============================================================================
// Custom RISC-V Tensix Reader Kernel #3 v2: Batched Kauffman Autocatalytic ODE
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t c_addr     = get_arg_val<uint32_t>(0);
    const uint32_t j_addr     = get_arg_val<uint32_t>(1);
    const uint32_t phi_addr   = get_arg_val<uint32_t>(2);
    const uint32_t start_tile = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_c   = tt::CBIndex::c_0;
    constexpr uint32_t cb_j   = tt::CBIndex::c_1;
    constexpr uint32_t cb_phi = tt::CBIndex::c_2;
    constexpr uint32_t BLOCK  = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_c);
    const DataFormat df       = get_dataformat(cb_c);

    const InterleavedAddrGenFast<true> s_c   = {.bank_base_address = c_addr,   .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_j   = {.bank_base_address = j_addr,   .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_phi = {.bank_base_address = phi_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_reserve_back(cb_c,   b);
        cb_reserve_back(cb_j,   b);
        cb_reserve_back(cb_phi, b);
        uint32_t l1_c   = get_write_ptr(cb_c);
        uint32_t l1_j   = get_write_ptr(cb_j);
        uint32_t l1_phi = get_write_ptr(cb_phi);
        for (uint32_t j = 0; j < b; ++j) {
            const uint32_t tid = start_tile + t + j;
            noc_async_read_tile(tid, s_c,   l1_c);
            noc_async_read_tile(tid, s_j,   l1_j);
            noc_async_read_tile(tid, s_phi, l1_phi);
            l1_c   += tile_bytes;
            l1_j   += tile_bytes;
            l1_phi += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_c,   b);
        cb_push_back(cb_j,   b);
        cb_push_back(cb_phi, b);
    }
}
