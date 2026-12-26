// ============================================================================
// tt-abiogenesis — Custom RISC-V Reader Kernel (BRISC / NoC 0):
//   Single-Pass Fused L1 Wet-Dry Prebiotic Strand-Release & Thermal Fitness
//   (Damer & Deamer 2020; Szostak product-inhibition; arXiv:2606.09879)
//
// Fuses 17 separate ops into ONE Grayskull launch across 8 contiguous CBs:
//   Release = sigmoid((T_dry - Tm) * inv_width)
//   Fitness = max(0.05, (0.30 + 1.65*Stab + 0.55*Paired)
//                     * (0.35 + 0.65*Release)
//                     * (0.80 + 0.40*MfeProb))
//
// Dual-NoC Full-Duplex Split (BLOCK=8, 16-tile double-buffered CBs):
//   BRISC  (NoC 0): RX Stab (CB0) + Paired (CB1), TX FitOut (CB7)
//   NCRISC (NoC 1): RX Tm   (CB2) + MfeProb(CB3), TX RelOut (CB6)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t stab_addr   = get_arg_val<uint32_t>(0);
    const uint32_t pair_addr   = get_arg_val<uint32_t>(1);
    const uint32_t fit_addr    = get_arg_val<uint32_t>(2);
    const uint32_t tile_offset = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(4);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_stab = tt::CBIndex::c_0;
    constexpr uint32_t cb_pair = tt::CBIndex::c_1;
    constexpr uint32_t cb_fit  = tt::CBIndex::c_7;
    constexpr uint32_t BLOCK   = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_stab);
    const DataFormat df       = get_dataformat(cb_stab);

    const InterleavedAddrGenFast<true> s_stab = {stab_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_pair = {pair_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_fit  = {fit_addr,  tile_bytes, df};

    uint32_t out_t = 0;
    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_stab, b);
        cb_reserve_back(cb_pair, b);
        uint32_t l1_s = get_write_ptr(cb_stab);
        uint32_t l1_p = get_write_ptr(cb_pair);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(tile_offset + t + j, s_stab, l1_s);
            noc_async_read_tile(tile_offset + t + j, s_pair, l1_p);
            l1_s += tile_bytes;
            l1_p += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_stab, b);
        cb_push_back(cb_pair, b);

        // Pipelined NoC 0 TX: drain previous Fitness block while TRISC computes current block!
        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_fit, ob);
            uint32_t l1_f = get_read_ptr(cb_fit);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(tile_offset + out_t + j, s_fit, l1_f);
                l1_f += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_fit, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_fit, ob);
        uint32_t l1_f = get_read_ptr(cb_fit);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(tile_offset + out_t + j, s_fit, l1_f);
            l1_f += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_fit, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
