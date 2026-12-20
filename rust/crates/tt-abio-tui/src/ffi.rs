#![allow(dead_code)]
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int};

#[repr(C)]
pub struct AbioEngineHandle {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Debug)]
pub struct AbioCardTelemetryC {
    pub dev_id: i32,
    pub present: i32,
    pub board_type: [c_char; 64],
    pub pci_bdf: [c_char; 32],
    pub temp_c: c_double,
    pub power_w: c_double,
    pub aiclk_mhz: c_double,
    pub voltage_v: c_double,
    pub current_a: c_double,
    pub aer_total: u64,
}

extern "C" {
    fn abio_create(enable_tt: i32, enable_dual: i32, kernel_dir: *const c_char) -> *mut AbioEngineHandle;
    fn abio_destroy(h: *mut AbioEngineHandle);
    fn abio_compiled_with_tt() -> i32;
    fn abio_is_silicon_ready(h: *const AbioEngineHandle) -> i32;
    fn abio_available_card_mask(h: *const AbioEngineHandle) -> i32;
    fn abio_get_active_mode(h: *const AbioEngineHandle) -> i32;
    fn abio_set_active_mode(h: *mut AbioEngineHandle, mode: i32) -> i32;
    fn abio_describe_backend(h: *const AbioEngineHandle, buf: *mut c_char, cap: u32) -> i32;
    fn abio_read_telemetry(dev_id: i32, out: *mut AbioCardTelemetryC) -> i32;

    fn abio_run_fold_json(
        h: *mut AbioEngineHandle, seq_or_empty: *const c_char, count: u32,
        len: u32, temp_k: c_double, is_dna: c_int, seed: u64, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_quasispecies_json(
        h: *mut AbioEngineHandle, genotypes: u32, len: u32, sigma: c_double, gens: u32,
        seed: u64, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_raf_sweep_json(
        h: *mut AbioEngineHandle, species: u32, len: u32, steps: u32,
        seed: u64, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_coop_race_json(
        h: *mut AbioEngineHandle, n_coop: u32, n_self: u32, steps: u32,
        seed: u64, noise_sigma: c_double, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_homology_json(
        h: *mut AbioEngineHandle, count: u32, len: u32, k: u32, tau: c_float,
        seed: u64, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_wetdry_json(
        h: *mut AbioEngineHandle, pop: u32, len: u32, cycles: u32,
        hydrolysis: c_double, ligation: c_double, mutation: c_double, seed: u64,
        out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_neutral_net_json(
        h: *mut AbioEngineHandle, seq_or_empty: *const c_char, len: u32,
        neighbors: u32, temp_k: c_double, seed: u64, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_evo_search_json(
        h: *mut AbioEngineHandle, target: i32, gens: u32,
        seed: u64, temp_k: c_double, is_dna: c_int, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_monte_carlo_json(
        h: *mut AbioEngineHandle, target: i32, trials: u32,
        seed: u64, temp_k: c_double, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_dna_saturation_json(
        h: *mut AbioEngineHandle, dna_length: u32, burst_iters: u32,
        quick: c_int, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_run_dna_burnin_tick_json(
        h: *mut AbioEngineHandle, dna_length: u32, batch_n: u32,
        burst_iters: u32, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_load_fasta_file(
        h: *mut AbioEngineHandle, fasta_path: *const c_char, out: *mut c_char, cap: u32,
    ) -> i32;
    fn abio_set_use_fasta(h: *mut AbioEngineHandle, enable: c_int) -> i32;
    fn abio_bench_kernels_json(
        h: *mut AbioEngineHandle, rows: u32, cols: u32, out: *mut c_char, cap: u32,
    ) -> i32;
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CardTelemetry {
    pub dev_id: i32,
    pub present: bool,
    pub board_type: String,
    pub pci_bdf: String,
    pub temp_c: f64,
    pub power_w: f64,
    pub aiclk_mhz: f64,
    pub voltage_v: f64,
    pub current_a: f64,
    pub aer_total: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct FoldItem {
    pub id: String,
    pub seq: String,
    pub db: String,
    pub gc: f64,
    pub mfe: f64,
    pub ens_fe: f64,
    pub mfe_prob: f64,
    pub tm_c: f64,
    pub paired: f64,
    pub loops: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct FoldReport {
    pub backend: String,
    pub total_ms: f64,
    pub silicon_ms: f64,
    pub temp_k: f64,
    pub items_card0: u32,
    pub items_card1: u32,
    pub results: Vec<FoldItem>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct QsPoint {
    pub mu: f64,
    pub mf: f64,
    pub div: f64,
    pub hd: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct QsReport {
    pub backend: String,
    pub compute_ms: f64,
    pub theo_mu: f64,
    pub emp_mu: f64,
    pub items_card0: u32,
    pub items_card1: u32,
    pub curve: Vec<QsPoint>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct RafPoint {
    pub p: f64,
    pub raf: u32,
    pub caf: u32,
    pub irr: u32,
    pub biomass: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct RafReport {
    pub backend: String,
    pub total_ms: f64,
    pub items_card0: u32,
    pub items_card1: u32,
    pub points: Vec<RafPoint>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct CoopRaceReport {
    pub backend: String,
    pub compute_ms: f64,
    pub final_coop: f64,
    pub final_selfish: f64,
    pub ratio: f64,
    pub coop: Vec<f64>,
    pub selfish: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct HomHit {
    pub a: String,
    pub b: String,
    pub cos: f64,
    pub sw: i32,
    pub id: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct HomReport {
    pub backend: String,
    pub total_ms: f64,
    pub compute_ms: f64,
    pub mpairs_s: f64,
    pub pairs_above_tau: u32,
    pub hh_motifs: u32,
    pub trna_motifs: u32,
    pub purine_motifs: u32,
    pub items_card0: u32,
    pub items_card1: u32,
    pub hits: Vec<HomHit>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct WetDryPoint {
    pub c: u32,
    pub len: f64,
    pub gc: f64,
    pub mfe: f64,
    pub tm: f64,
    pub rel: f64,
    pub proto: u32,
    pub ribo: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct WetDryReport {
    pub backend: String,
    pub compute_ms: f64,
    pub best_mfe: f64,
    pub best_seq: String,
    pub best_db: String,
    pub items_card0: u32,
    pub items_card1: u32,
    pub history: Vec<WetDryPoint>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct NeutralNetReport {
    pub backend: String,
    pub compute_ms: f64,
    pub focal_seq: String,
    pub focal_db: String,
    pub mfe: f64,
    pub mfe_prob: f64,
    pub neighbors: u32,
    pub strict: u32,
    pub near: u32,
    pub rho: f64,
    pub unique: u32,
    pub eps: f64,
    pub mean_dbp: f64,
    pub mean_dmfe: f64,
    pub items_card0: u32,
    pub items_card1: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct EvoSearchReport {
    pub experiment: String,
    pub backend: String,
    pub generations: u32,
    pub seed_used: u64,
    pub metric: String,
    pub init: f64,
    pub best: f64,
    pub delta: f64,
    pub summary: String,
    pub best_seq: String,
    pub best_db: String,
    pub compute_ms: f64,
    pub items_card0: u32,
    pub items_card1: u32,
    pub traj: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct MonteCarloReport {
    pub experiment: String,
    pub backend: String,
    pub metric: String,
    pub criterion: String,
    pub trials: u32,
    pub base_seed: u64,
    pub mean: f64,
    pub std: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub min: f64,
    pub p05: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
    pub phase_prob: f64,
    pub compute_ms: f64,
    pub items_card0: u32,
    pub items_card1: u32,
    pub hist: Vec<u32>,
    pub samples: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct DnaSatRampPoint {
    pub n: u32,
    pub pairs: u64,
    pub ms: f64,
    pub mpairs: f64,
    pub gbp: f64,
    pub gflops: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct DnaSatWorkloadRow {
    pub name: String,
    pub unit: String,
    pub n: u32,
    pub rate: f64,
    pub gbp: f64,
    pub gflops: f64,
    pub ms: f64,
    pub per_w: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct DnaSatDeviceBar {
    pub dev: String,
    pub cores: u32,
    pub mpairs: f64,
    pub gbp: f64,
    pub gflops: f64,
    pub power: f64,
    pub temp: f64,
    pub clk: f64,
    pub speedup: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct DnaSaturationReport {
    pub backend: String,
    #[serde(default)]
    pub source: String,
    pub dna_len: u32,
    pub iters: u32,
    pub total_ms: f64,
    pub peak_mpairs: f64,
    pub peak_gbp: f64,
    pub peak_tflops: f64,
    pub fold_kseq: f64,
    pub dual_eff: f64,
    pub sat_ratio: f64,
    pub power_w: f64,
    pub mpairs_w: f64,
    pub c0_temp: f64,
    pub c0_power: f64,
    pub c0_clk: f64,
    pub c1_temp: f64,
    pub c1_power: f64,
    pub c1_clk: f64,
    pub aer: u64,
    pub ramp: Vec<DnaSatRampPoint>,
    pub workloads: Vec<DnaSatWorkloadRow>,
    pub devices: Vec<DnaSatDeviceBar>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct DnaBurnInTick {
    pub backend: String,
    #[serde(default)]
    pub source: String,
    pub n: u32,
    pub dna_len: u32,
    pub iters: u32,
    pub pairs: u64,
    pub ms: f64,
    pub mpairs_4mer: f64,
    pub mpairs_ham: f64,
    pub gbp: f64,
    pub tflops: f64,
    pub c0_temp: f64,
    pub c0_power: f64,
    pub c0_clk: f64,
    pub c1_temp: f64,
    pub c1_power: f64,
    pub c1_clk: f64,
    pub power_w: f64,
    pub mpairs_w: f64,
    pub aer: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct FastaLoadInfo {
    pub loaded: bool,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub count: u32,
    #[serde(default)]
    pub min_len: u32,
    #[serde(default)]
    pub max_len: u32,
    #[serde(default)]
    pub mean_len: f64,
    #[serde(default)]
    pub mean_gc: f64,
    #[serde(default)]
    pub is_dna: bool,
    #[serde(default)]
    pub error: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct KernelEntry {
    pub name: String,
    pub card: String,
    pub unfused_us: f64,
    pub fused_us: f64,
    pub speedup: f64,
    pub pcc: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct KernelBenchReport {
    pub kernels: Vec<KernelEntry>,
}

pub struct AbioEngine {
    ptr: *mut AbioEngineHandle,
}

impl AbioEngine {
    pub fn new(enable_tt: bool, enable_dual: bool, kernel_dir: &str) -> Result<Self> {
        let cdir = CString::new(kernel_dir)?;
        let ptr = unsafe { abio_create(enable_tt as i32, enable_dual as i32, cdir.as_ptr()) };
        if ptr.is_null() {
            return Err(anyhow!("Failed to create AbioEngineHandle"));
        }
        Ok(Self { ptr })
    }

    pub fn compiled_with_tt() -> bool {
        unsafe { abio_compiled_with_tt() != 0 }
    }

    pub fn is_silicon_ready(&self) -> bool {
        unsafe { abio_is_silicon_ready(self.ptr) != 0 }
    }

    pub fn available_card_mask(&self) -> i32 {
        unsafe { abio_available_card_mask(self.ptr) }
    }

    pub fn active_mode(&self) -> i32 {
        unsafe { abio_get_active_mode(self.ptr) }
    }

    pub fn set_active_mode(&mut self, mode: i32) -> bool {
        unsafe { abio_set_active_mode(self.ptr, mode) != 0 }
    }

    pub fn describe(&self) -> String {
        let mut buf = vec![0u8; 256];
        unsafe {
            abio_describe_backend(self.ptr, buf.as_mut_ptr() as *mut c_char, buf.len() as u32);
            CStr::from_ptr(buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn read_telemetry(dev_id: i32) -> CardTelemetry {
        let mut raw = AbioCardTelemetryC {
            dev_id,
            present: 0,
            board_type: [0; 64],
            pci_bdf: [0; 32],
            temp_c: 0.0,
            power_w: 0.0,
            aiclk_mhz: 0.0,
            voltage_v: 0.0,
            current_a: 0.0,
            aer_total: 0,
        };
        let ok = unsafe { abio_read_telemetry(dev_id, &mut raw) != 0 };
        let board_type = unsafe {
            CStr::from_ptr(raw.board_type.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let pci_bdf = unsafe {
            CStr::from_ptr(raw.pci_bdf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        CardTelemetry {
            dev_id: raw.dev_id,
            present: ok,
            board_type,
            pci_bdf,
            temp_c: raw.temp_c,
            power_w: raw.power_w,
            aiclk_mhz: raw.aiclk_mhz,
            voltage_v: raw.voltage_v,
            current_a: raw.current_a,
            aer_total: raw.aer_total,
        }
    }

    fn call_json<T: for<'de> Deserialize<'de>>(&mut self, f: impl FnOnce(*mut AbioEngineHandle, *mut c_char, u32) -> i32) -> Result<T> {
        let mut buf = vec![0u8; 256 * 1024];
        let n = f(self.ptr, buf.as_mut_ptr() as *mut c_char, buf.len() as u32);
        if n < 0 {
            return Err(anyhow!("C-ABI call returned error code {}", n));
        }
        let s = std::str::from_utf8(&buf[..n as usize])?;
        let parsed: T = serde_json::from_str(s)
            .map_err(|e| anyhow!("JSON decode error: {} | payload: {}", e, &s[..s.len().min(200)]))?;
        Ok(parsed)
    }

    pub fn run_fold(&mut self, count: u32, len: u32, temp_k: f64, is_dna: bool, seed: u64) -> Result<FoldReport> {
        let empty = CString::new("")?;
        self.call_json(|p, b, c| unsafe {
            abio_run_fold_json(p, empty.as_ptr(), count, len, temp_k, is_dna as c_int, seed, b, c)
        })
    }

    pub fn run_quasispecies(&mut self, genotypes: u32, len: u32, sigma: f64, gens: u32, seed: u64) -> Result<QsReport> {
        self.call_json(|p, b, c| unsafe {
            abio_run_quasispecies_json(p, genotypes, len, sigma, gens, seed, b, c)
        })
    }

    pub fn run_raf_sweep(&mut self, species: u32, len: u32, steps: u32, seed: u64) -> Result<RafReport> {
        self.call_json(|p, b, c| unsafe { abio_run_raf_sweep_json(p, species, len, steps, seed, b, c) })
    }

    pub fn run_coop_race(&mut self, n_coop: u32, n_self: u32, steps: u32, seed: u64, noise: f64) -> Result<CoopRaceReport> {
        self.call_json(|p, b, c| unsafe { abio_run_coop_race_json(p, n_coop, n_self, steps, seed, noise, b, c) })
    }

    pub fn run_homology(&mut self, count: u32, len: u32, k: u32, tau: f32, seed: u64) -> Result<HomReport> {
        self.call_json(|p, b, c| unsafe { abio_run_homology_json(p, count, len, k, tau, seed, b, c) })
    }

    pub fn run_wetdry(&mut self, pop: u32, len: u32, cycles: u32, seed: u64) -> Result<WetDryReport> {
        self.call_json(|p, b, c| unsafe {
            abio_run_wetdry_json(p, pop, len, cycles, 0.14, 0.16, 0.012, seed, b, c)
        })
    }

    pub fn run_neutral_net(&mut self, len: u32, neighbors: u32, temp_k: f64, seed: u64) -> Result<NeutralNetReport> {
        let empty = CString::new("")?;
        self.call_json(|p, b, c| unsafe {
            abio_run_neutral_net_json(p, empty.as_ptr(), len, neighbors, temp_k, seed, b, c)
        })
    }

    pub fn run_evo_search(&mut self, target: i32, gens: u32, seed: u64, temp_k: f64, is_dna: bool) -> Result<EvoSearchReport> {
        self.call_json(|p, b, c| unsafe {
            abio_run_evo_search_json(p, target, gens, seed, temp_k, is_dna as c_int, b, c)
        })
    }

    pub fn run_monte_carlo(&mut self, target: i32, trials: u32, seed: u64, temp_k: f64) -> Result<MonteCarloReport> {
        self.call_json(|p, b, c| unsafe {
            abio_run_monte_carlo_json(p, target, trials, seed, temp_k, b, c)
        })
    }

    pub fn run_dna_saturation(&mut self, dna_len: u32, burst_iters: u32, quick: bool) -> Result<DnaSaturationReport> {
        self.call_json(|p, b, c| unsafe {
            abio_run_dna_saturation_json(p, dna_len, burst_iters, quick as c_int, b, c)
        })
    }

    pub fn run_dna_burnin_tick(&mut self, dna_len: u32, batch_n: u32, burst_iters: u32) -> Result<DnaBurnInTick> {
        self.call_json(|p, b, c| unsafe {
            abio_run_dna_burnin_tick_json(p, dna_len, batch_n, burst_iters, b, c)
        })
    }

    pub fn load_fasta_file(&mut self, path: &str) -> Result<FastaLoadInfo> {
        let cpath = CString::new(path)?;
        self.call_json(|p, b, c| unsafe { abio_load_fasta_file(p, cpath.as_ptr(), b, c) })
    }

    pub fn set_use_fasta(&mut self, enable: bool) -> bool {
        unsafe { abio_set_use_fasta(self.ptr, enable as c_int) != 0 }
    }

    pub fn bench_kernels(&mut self, rows: u32, cols: u32) -> Result<KernelBenchReport> {
        self.call_json(|p, b, c| unsafe { abio_bench_kernels_json(p, rows, cols, b, c) })
    }
}

impl Drop for AbioEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { abio_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
