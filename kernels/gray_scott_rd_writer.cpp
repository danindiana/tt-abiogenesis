// ============================================================================
// tt-abiogenesis — Kernel #6: Fused L1 2D 5-Point MatMul-Halo Gray-Scott RD
//   NCRISC Dataflow (RISCV_1 / NOC_1): Streams periodic 5-point V neighborhood
//   (V_c, V_N, V_S, V_W, V_E) -> CB1 and writes clamped V_next from CB7 -> DRAM.
//   Achieves exact 50/50 Dual-NoC balance with BRISC U-engine!
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t v_in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t start_tr    = get_arg_val<uint32_t>(2);
    const uint32_t start_tc    = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(4);
    const uint32_t Mt          = get_arg_val<uint32_t>(5);
    const uint32_t Nt          = get_arg_val<uint32_t>(6);
    if (num_tiles == 0u || Mt == 0u || Nt == 0u) return;

    constexpr uint32_t cb_v     = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_7;

    const uint32_t tile_bytes = get_tile_size(cb_v);
    const DataFormat df = get_dataformat(cb_v);

    const InterleavedAddrGenFast<true> s_in  = {.bank_base_address = v_in_addr,  .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = v_out_addr, .page_size = tile_bytes, .data_format = df};

    uint32_t tr = start_tr;
    uint32_t tc = start_tc;
    uint32_t row_base = 0u;
    for (uint32_t r = 0u; r < start_tr; ++r) row_base += Nt;
    uint32_t total_grid_tiles = 0u;
    for (uint32_t r = 0u; r < Mt; ++r) total_grid_tiles += Nt;

    uint32_t prev_tile_id = 0u;
    for (uint32_t i = 0u; i < num_tiles; ++i) {
        const uint32_t c_id = row_base + tc;
        const uint32_t n_id = (tr == 0u) ? (total_grid_tiles - Nt + tc) : (row_base - Nt + tc);
        const uint32_t s_id = (tr + 1u == Mt) ? tc : (row_base + Nt + tc);
        const uint32_t w_id = row_base + ((tc == 0u) ? (Nt - 1u) : (tc - 1u));
        const uint32_t e_id = row_base + ((tc + 1u == Nt) ? 0u : (tc + 1u));

        cb_reserve_back(cb_v, 5u);
        const uint32_t dst = get_write_ptr(cb_v);
        noc_async_read_tile(c_id, s_in, dst);
        noc_async_read_tile(n_id, s_in, dst + tile_bytes);
        noc_async_read_tile(s_id, s_in, dst + 2u * tile_bytes);
        noc_async_read_tile(w_id, s_in, dst + 3u * tile_bytes);
        noc_async_read_tile(e_id, s_in, dst + 4u * tile_bytes);

        if (i > 0u) {
            cb_wait_front(cb_v_out, 1u);
            noc_async_write_tile(prev_tile_id, s_out, get_read_ptr(cb_v_out));
            noc_async_write_barrier();
            cb_pop_front(cb_v_out, 1u);
        }

        noc_async_read_barrier();
        cb_push_back(cb_v, 5u);

        prev_tile_id = c_id;
        if (++tc == Nt) {
            tc = 0u;
            ++tr;
            row_base += Nt;
        }
    }

    cb_wait_front(cb_v_out, 1u);
    noc_async_write_tile(prev_tile_id, s_out, get_read_ptr(cb_v_out));
    noc_async_write_barrier();
    cb_pop_front(cb_v_out, 1u);
}
