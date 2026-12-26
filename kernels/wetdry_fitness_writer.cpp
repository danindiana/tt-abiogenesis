// ============================================================================
// tt-abiogenesis — Custom RISC-V Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Fused L1 Wet-Dry Prebiotic Thermal Fitness Kernel
//   - NoC 1 RX: streams Tm (CB2) + MfeProb (CB3) in parallel with BRISC!
//   - NoC 1 TX: drains Release (CB6) to DRAM!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t tm_addr     = get_arg_val<uint32_t>(0);
    const uint32_t mfe_addr    = get_arg_val<uint32_t>(1);
    const uint32_t rel_addr    = get_arg_val<uint32_t>(2);
    const uint32_t tile_offset = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(4);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_tm  = tt::CBIndex::c_2;
    constexpr uint32_t cb_mfe = tt::CBIndex::c_3;
    constexpr uint32_t cb_rel = tt::CBIndex::c_6;
    constexpr uint32_t BLOCK  = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_tm);
    const DataFormat df       = get_dataformat(cb_tm);

    const InterleavedAddrGenFast<true> s_tm  = {tm_addr,  tile_bytes, df};
    const InterleavedAddrGenFast<true> s_mfe = {mfe_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_rel = {rel_addr, tile_bytes, df};

    uint32_t out_t = 0;
    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_tm,  b);
        cb_reserve_back(cb_mfe, b);
        uint32_t l1_tm = get_write_ptr(cb_tm);
        uint32_t l1_mf = get_write_ptr(cb_mfe);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(tile_offset + t + j, s_tm,  l1_tm);
            noc_async_read_tile(tile_offset + t + j, s_mfe, l1_mf);
            l1_tm += tile_bytes;
            l1_mf += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_tm,  b);
        cb_push_back(cb_mfe, b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_rel, ob);
            uint32_t l1_r = get_read_ptr(cb_rel);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(tile_offset + out_t + j, s_rel, l1_r);
                l1_r += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_rel, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_rel, ob);
        uint32_t l1_r = get_read_ptr(cb_rel);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(tile_offset + out_t + j, s_rel, l1_r);
            l1_r += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_rel, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
