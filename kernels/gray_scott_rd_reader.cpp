// ============================================================================
// tt-abiogenesis — Kernel #6: Fused L1 2D 5-Point MatMul-Halo Gray-Scott RD
//   BRISC Dataflow (RISCV_0 / NOC_0): Synthesizes L1 Stencil Pack [D1, E_top, E_bot],
//   streams periodic 5-point U neighborhood (U_c, U_N, U_S, U_W, U_E) -> CB0,
//   and writes clamped U_next from CB6 -> DRAM (100% symmetric with NCRISC V-engine).
//
// Refactors:
//   - Piarulli et al. (May 2026, arXiv:2605.07599): MatMul Stencils on Tenstorrent
//   - PrismStencil (Oct 2026, arXiv:2610.18382): Tensorized Stencil-to-MatMul
//   - Brown et al. (arXiv:2409.18835): Stencils on Grayskull
//   - NOMUS-preview (Dec 2026, arXiv:2612.27896): 2D Gray-Scott Reaction-Diffusion
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

static inline uint32_t gs_tile_idx(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return (face << 8) | ((r & 15u) << 4) | (c & 15u);
}

void kernel_main() {
    const uint32_t u_in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t u_out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t start_tr    = get_arg_val<uint32_t>(2);
    const uint32_t start_tc    = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(4);
    const uint32_t Mt          = get_arg_val<uint32_t>(5);
    const uint32_t Nt          = get_arg_val<uint32_t>(6);
    if (num_tiles == 0u || Mt == 0u || Nt == 0u) return;

    constexpr uint32_t cb_u     = tt::CBIndex::c_0;
    constexpr uint32_t cb_sten  = tt::CBIndex::c_2;
    constexpr uint32_t cb_u_out = tt::CBIndex::c_6;

    const uint32_t tile_bytes = get_tile_size(cb_u);
    const DataFormat df = get_dataformat(cb_u);

    const InterleavedAddrGenFast<true> s_in  = {.bank_base_address = u_in_addr,  .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = u_out_addr, .page_size = tile_bytes, .data_format = df};

    // 1. Synthesize 3 constant 32x32 BF16 stencil matrices [D1, E_top, E_bot] ONCE in L1 (ZERO DRAM reads!)
    cb_reserve_back(cb_sten, 3u);
    const uint32_t sten_base = get_write_ptr(cb_sten);
    uint32_t* sten_u32 = reinterpret_cast<uint32_t*>(sten_base);
    for (uint32_t i = 0u; i < 3u * 512u; ++i) sten_u32[i] = 0u;

    uint16_t* d1    = reinterpret_cast<uint16_t*>(sten_base);
    uint16_t* e_top = reinterpret_cast<uint16_t*>(sten_base + tile_bytes);
    uint16_t* e_bot = reinterpret_cast<uint16_t*>(sten_base + 2u * tile_bytes);

    constexpr uint16_t BF16_POS1 = 0x3F80u; // +1.0f
    constexpr uint16_t BF16_NEG2 = 0xC000u; // -2.0f
    for (uint32_t i = 0u; i < 32u; ++i) {
        d1[gs_tile_idx(i, i)] = BF16_NEG2;
        if (i > 0u)  d1[gs_tile_idx(i, i - 1u)] = BF16_POS1;
        if (i < 31u) d1[gs_tile_idx(i, i + 1u)] = BF16_POS1;
    }
    e_top[gs_tile_idx(0u, 31u)] = BF16_POS1; // E_top @ U_N -> top halo row; U_E @ E_top -> right halo col
    e_bot[gs_tile_idx(31u, 0u)] = BF16_POS1; // E_bot @ U_S -> bot halo row; U_W @ E_bot -> left halo col
    asm volatile("" ::: "memory");
    cb_push_back(cb_sten, 3u);

    // 2. Pipelined 5-point periodic U neighborhood read + 1-tile-lagged U_next writeback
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

        cb_reserve_back(cb_u, 5u);
        const uint32_t dst = get_write_ptr(cb_u);
        noc_async_read_tile(c_id, s_in, dst);
        noc_async_read_tile(n_id, s_in, dst + tile_bytes);
        noc_async_read_tile(s_id, s_in, dst + 2u * tile_bytes);
        noc_async_read_tile(w_id, s_in, dst + 3u * tile_bytes);
        noc_async_read_tile(e_id, s_in, dst + 4u * tile_bytes);

        // Drain previous tile's U_next while current 5-tile U neighborhood is in flight!
        if (i > 0u) {
            cb_wait_front(cb_u_out, 1u);
            noc_async_write_tile(prev_tile_id, s_out, get_read_ptr(cb_u_out));
            noc_async_write_barrier();
            cb_pop_front(cb_u_out, 1u);
        }

        noc_async_read_barrier();
        cb_push_back(cb_u, 5u);

        prev_tile_id = c_id;
        if (++tc == Nt) {
            tc = 0u;
            ++tr;
            row_base += Nt;
        }
    }

    // Drain final tile's U_next
    cb_wait_front(cb_u_out, 1u);
    noc_async_write_tile(prev_tile_id, s_out, get_read_ptr(cb_u_out));
    noc_async_write_barrier();
    cb_pop_front(cb_u_out, 1u);
}
