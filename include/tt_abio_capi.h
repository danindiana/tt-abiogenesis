#pragma once
/* ============================================================================
 * tt-abiogenesis — Stable C99 FFI ABI for Rust / Ratatui TUI & External Tools
 * Builds in two drop-in variants:
 *   - lib/libtt_abio_capi.so    (Portable CPU FP32, zero tt-metal deps)
 *   - lib/libtt_abio_capi_tt.so (Live Dual Tenstorrent Grayskull 196-core)
 * ============================================================================ */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AbioEngineHandle AbioEngineHandle;

typedef struct {
    int32_t  dev_id;
    int32_t  present;
    char     board_type[64];
    char     pci_bdf[32];
    double   temp_c;
    double   power_w;
    double   aiclk_mhz;
    double   voltage_v;
    double   current_a;
    uint64_t aer_total;
} AbioCardTelemetryC;

/* Lifecycle & Hardware Mode Control */
AbioEngineHandle* abio_create(int32_t enable_tt, int32_t enable_dual, const char* kernel_dir);
void              abio_destroy(AbioEngineHandle* h);
int32_t           abio_compiled_with_tt(void);
int32_t           abio_is_silicon_ready(const AbioEngineHandle* h);
int32_t           abio_available_card_mask(const AbioEngineHandle* h);
int32_t           abio_get_active_mode(const AbioEngineHandle* h);
int32_t           abio_set_active_mode(AbioEngineHandle* h, int32_t mode); /* 0=CPU,1=Card0,2=Card1,3=Dual */
int32_t           abio_describe_backend(const AbioEngineHandle* h, char* buf, uint32_t cap);

/* Lock-Free Sysfs Telemetry */
int32_t abio_read_telemetry(int32_t dev_id, AbioCardTelemetryC* out);

/* All 6 Research Modules + Coop-Race + Evo-Search + Monte-Carlo + Kernel Benchmarks -> JSON */
/* seed == 0 draws fresh OS entropy; nonzero seed is deterministic reproducible */
int32_t abio_run_fold_json(AbioEngineHandle* h, const char* seq_or_empty, uint32_t count,
                           uint32_t len, double temp_k, int32_t is_dna, uint64_t seed, char* out, uint32_t cap);
int32_t abio_run_quasispecies_json(AbioEngineHandle* h, uint32_t genotypes, uint32_t len,
                                   double sigma, uint32_t gens, uint64_t seed, char* out, uint32_t cap);
int32_t abio_run_raf_sweep_json(AbioEngineHandle* h, uint32_t species, uint32_t len,
                                uint32_t steps, uint64_t seed, char* out, uint32_t cap);
int32_t abio_run_coop_race_json(AbioEngineHandle* h, uint32_t n_coop, uint32_t n_self,
                                uint32_t steps, uint64_t seed, double noise_sigma, char* out, uint32_t cap);
int32_t abio_run_homology_json(AbioEngineHandle* h, uint32_t count, uint32_t len,
                               uint32_t k, float tau, uint64_t seed, char* out, uint32_t cap);
int32_t abio_run_wetdry_json(AbioEngineHandle* h, uint32_t pop, uint32_t len, uint32_t cycles,
                             double hydrolysis, double ligation, double mutation, uint64_t seed,
                             char* out, uint32_t cap);
int32_t abio_run_neutral_net_json(AbioEngineHandle* h, const char* seq_or_empty, uint32_t len,
                                  uint32_t neighbors, double temp_k, uint64_t seed, char* out, uint32_t cap);
/* target: 0=Fold, 1=Quasispecies, 2=RAF, 3=CoopRace, 4=Homology, 5=WetDry, 6=NeutralNet */
int32_t abio_run_evo_search_json(AbioEngineHandle* h, int32_t target, uint32_t gens,
                                 uint64_t seed, double temp_k, int32_t is_dna, char* out, uint32_t cap);
int32_t abio_run_monte_carlo_json(AbioEngineHandle* h, int32_t target, uint32_t trials,
                                  uint64_t seed, double temp_k, char* out, uint32_t cap);
int32_t abio_run_dna_saturation_json(AbioEngineHandle* h, uint32_t dna_length, uint32_t burst_iters,
                                     int32_t quick, char* out, uint32_t cap);
int32_t abio_run_dna_burnin_tick_json(AbioEngineHandle* h, uint32_t dna_length, uint32_t batch_n,
                                      uint32_t burst_iters, char* out, uint32_t cap);
int32_t abio_load_fasta_file(AbioEngineHandle* h, const char* fasta_path, char* out, uint32_t cap);
int32_t abio_set_use_fasta(AbioEngineHandle* h, int32_t enable);
int32_t abio_bench_kernels_json(AbioEngineHandle* h, uint32_t rows, uint32_t cols,
                                char* out, uint32_t cap);

#ifdef __cplusplus
}
#endif
