// ============================================================================
// Custom RISC-V Tensix Reader Kernel #2: Eigen Quasispecies Replicator Step
// Reads mutated offspring density QX (CB0) and previous population X_prev (CB1)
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

    const uint32_t tile_bytes = get_tile_size(cb_qx);
    const DataFormat df       = get_dataformat(cb_qx);

    const InterleavedAddrGenFast<true> s_qx = {
        .bank_base_address = qx_addr, .page_size = tile_bytes, .data_format = df
    };
    const InterleavedAddrGenFast<true> s_x = {
        .bank_base_address = x_addr, .page_size = tile_bytes, .data_format = df
    };

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_qx, 1);
        cb_reserve_back(cb_x, 1);
        noc_async_read_tile(tid, s_qx, get_write_ptr(cb_qx));
        noc_async_read_tile(tid, s_x,  get_write_ptr(cb_x));
        noc_async_read_barrier();
        cb_push_back(cb_qx, 1);
        cb_push_back(cb_x, 1);
    }
}
