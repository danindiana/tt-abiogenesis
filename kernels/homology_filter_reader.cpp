// ============================================================================
// Custom RISC-V Tensix Reader Kernel #4: Thresholded Sequence Homology Filter
// Reads k-mer pairwise cosine similarity matrix S (CB0)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t s_addr     = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_s = tt::CBIndex::c_0;

    const uint32_t tile_bytes = get_tile_size(cb_s);
    const DataFormat df       = get_dataformat(cb_s);

    const InterleavedAddrGenFast<true> s_in = {
        .bank_base_address = s_addr, .page_size = tile_bytes, .data_format = df
    };

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_reserve_back(cb_s, 1);
        noc_async_read_tile(start_tile + i, s_in, get_write_ptr(cb_s));
        noc_async_read_barrier();
        cb_push_back(cb_s, 1);
    }
}
