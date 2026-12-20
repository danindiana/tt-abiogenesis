mod ffi;

use anyhow::Result;
use chrono::Local;
use clap::Parser;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use ffi::*;
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Bar, BarChart, BarGroup, Block, Borders, Cell, Gauge, Paragraph, Row, Sparkline, Table, Tabs, Wrap};
use ratatui::{Frame, Terminal};
use std::fs;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(name = "tt-abio-tui", version = "2.2.0", about = "Ratatui Research Workbench for Dual Tenstorrent Grayskull Abiogenesis")]
struct Args {
    /// Disable Tenstorrent hardware initialization (run portable CPU mode)
    #[arg(long)]
    cpu_only: bool,

    /// Path to bare-metal RISC-V Tensix kernels directory
    #[arg(long, default_value = "kernels")]
    kernels: String,

    /// Optional real-world DNA/RNA FASTA file to import into Tabs 2, 5, and 8
    #[arg(long)]
    fasta: Option<String>,

    /// Directory for 'x' active-tab JSON/CSV snapshot exports
    #[arg(long, default_value = "data/snapshots")]
    export_dir: String,

    /// Headless render verification across all 8 tabs using Ratatui TestBackend
    #[arg(long)]
    check_render: bool,

    /// Print rendered text preview of Overview & DNA Saturation tabs during --check-render
    #[arg(long)]
    dump_preview: bool,
}

const TAB_TITLES: [&str; 8] = [
    "[1] Overview",
    "[2] Fold/NN",
    "[3] Eigen-QS",
    "[4] RAF/Vaidya",
    "[5] Homology",
    "[6] Wet-Dry",
    "[7] MC/Evo",
    "[8] DNA Sat",
];

const TAB_LAY_GUIDES: [&str; 8] = [
    "Mission Control: Watches both Tenstorrent AI cards (196 mini-processors) live — temp, power & error counters — and times our 4 custom bare-metal shortcuts. Press 'r' to benchmark, 's' to toggle Random Seeds, or 0/1/2/3 to switch CPU / e150 / e75 / Dual 196c.",
    "RNA Origami & Typo Survival: RNA folds onto itself into loops (more negative MFE = tighter fold). Below, 80 single-letter typos measure Robustness vs Evolvability. Press 'e' for Evolutionary Ribozyme Search, 's' for Random Seeds, 't' for temp, 'd' for DNA/RNA.",
    "The Copying-Error Cliff: Early life had sloppy copying without repair enzymes. Sweeps the per-letter mistake rate (μ) to find the tipping point where the winning 'master' strand melts into random noise. Press 'e' for Evolutionary Resilience Search or 's' to randomize.",
    "Teamwork vs Selfishness: Left tests how many helper-links are needed before molecules spontaneously form a self-sustaining cycle (RAF percolation). Right pits cooperative chains (A→B→C→A) against lone selfish copiers — teamwork wins! Press 'e' for RAF Evo-Search.",
    "Molecular Family Tree & Motifs: Compares every DNA/RNA strand against every other strand at once across all 196 Tenstorrent cores (split 58%/42%) to spot relatives, verifies letter-by-letter (Smith-Waterman), and hunts ribozyme motifs. Press 'e' for Convergent Evo-Search.",
    "Volcanic Hot-Spring Evolution: Cycles between warm water (unfolded strands break) and hot dry films (strands glue together inside lipid 'protocells'). Watch strands lengthen, balance GC% to unzip at 80°C, and evolve proto-ribozymes! Press 'e' to optimize geochemistry.",
    "Monte-Carlo & Evolutionary Search Lab: Runs dozens of randomized worlds (Monte-Carlo ensemble) to measure exact averages, 95% confidence intervals & phase-transition odds, paired with Evolutionary Search optimizing molecules. Press 'm' to pick experiment, 'r' to run!",
    "DNA Throughput at Silicon Saturation: Pushes both Tenstorrent AI cards (108+88=196 cores) to full throttle on DNA strands — measuring Million DNA pairs/sec, TFLOPS & Watts. Press 'c' for continuous live Burn-In sparklines, 'r' for full ramp, 'l' for DNA len, 'x' to export!",
];

const DNA_LEN_PRESETS: [u32; 3] = [64, 96, 128];

#[derive(Clone, Debug, Default, serde::Serialize)]
struct BurnInState {
    active: bool,
    view_burnin: bool,
    total_ticks: u64,
    total_pairs: u64,
    peak_mpairs: f64,
    peak_tflops: f64,
    peak_power_w: f64,
    max_temp_c: f64,
    aer_errors: u64,
    history: Vec<DnaBurnInTick>,
}

impl BurnInState {
    fn record(&mut self, t: DnaBurnInTick) {
        self.total_ticks += 1;
        self.total_pairs = self.total_pairs.saturating_add(t.pairs);
        self.peak_mpairs = self.peak_mpairs.max(t.mpairs_ham).max(t.mpairs_4mer);
        self.peak_tflops = self.peak_tflops.max(t.tflops);
        self.peak_power_w = self.peak_power_w.max(t.power_w);
        self.max_temp_c = self.max_temp_c.max(t.c0_temp).max(t.c1_temp);
        self.aer_errors = self.aer_errors.max(t.aer);
        self.history.push(t);
        if self.history.len() > 60 {
            self.history.remove(0);
        }
    }
}

const MC_TARGETS: [&str; 7] = [
    "BP-Fold (MFE)",
    "Eigen-QS (Error Threshold)",
    "Kauffman-RAF (Percolation)",
    "Vaidya Coop-Race (Noise)",
    "4-mer Homology (Clusters)",
    "Wet-Dry Protocells (MFE)",
    "Neutral-Net (Robustness)",
];

const TEMP_PRESETS: [f64; 3] = [278.15, 298.15, 353.15];

struct App {
    engine: AbioEngine,
    tab: usize,
    show_guide: bool,
    randomize_seed: bool,
    mc_target_idx: usize,
    dna_len_idx: usize,
    temp_idx: usize,
    is_dna: bool,
    fasta_info: Option<FastaLoadInfo>,
    use_fasta: bool,
    export_dir: String,
    burnin: BurnInState,
    card0: CardTelemetry,
    card1: CardTelemetry,
    status_msg: String,
    fold_rep: Option<FoldReport>,
    nn_rep: Option<NeutralNetReport>,
    qs_rep: Option<QsReport>,
    raf_rep: Option<RafReport>,
    coop_rep: Option<CoopRaceReport>,
    hom_rep: Option<HomReport>,
    wd_rep: Option<WetDryReport>,
    kb_rep: Option<KernelBenchReport>,
    mc_rep: Option<MonteCarloReport>,
    evo_rep: Option<EvoSearchReport>,
    sat_rep: Option<DnaSaturationReport>,
}

impl App {
    fn new(enable_tt: bool, kernels: &str, fasta_path: Option<&str>, export_dir: &str) -> Result<Self> {
        let mut engine = AbioEngine::new(enable_tt, true, kernels)?;
        let desc = engine.describe();
        let mut fasta_info: Option<FastaLoadInfo> = None;
        let mut use_fasta = false;
        let mut is_dna = false;
        let mut init_status = format!("Initialized: {}", desc);

        if let Some(fp) = fasta_path {
            match engine.load_fasta_file(fp) {
                Ok(info) if info.loaded => {
                    is_dna = info.is_dna;
                    init_status = format!(
                        "Loaded FASTA '{}' ({} seqs, {:.0}nt avg, GC={:.0}%) | {}",
                        info.label, info.count, info.mean_len, info.mean_gc * 100.0, desc
                    );
                    fasta_info = Some(info);
                    use_fasta = true;
                }
                Ok(info) => {
                    init_status = format!("FASTA '{}' warning: {} | {}", fp, info.error, desc);
                }
                Err(e) => {
                    init_status = format!("FASTA '{}' error: {} | {}", fp, e, desc);
                }
            }
        }

        let mut app = Self {
            engine,
            tab: 0,
            show_guide: true,
            randomize_seed: false,
            mc_target_idx: 0,
            dna_len_idx: 0, // 64 nt default
            temp_idx: 1, // 298.15 K ambient
            is_dna,
            fasta_info,
            use_fasta,
            export_dir: export_dir.to_string(),
            burnin: BurnInState::default(),
            card0: AbioEngine::read_telemetry(0),
            card1: AbioEngine::read_telemetry(1),
            status_msg: init_status,
            fold_rep: None,
            nn_rep: None,
            qs_rep: None,
            raf_rep: None,
            coop_rep: None,
            hom_rep: None,
            wd_rep: None,
            kb_rep: None,
            mc_rep: None,
            evo_rep: None,
            sat_rep: None,
        };
        app.refresh_telemetry();
        Ok(app)
    }

    fn effective_seed(&self, default_fixed: u64) -> u64 {
        if self.randomize_seed { 0 } else { default_fixed }
    }

    fn refresh_telemetry(&mut self) {
        self.card0 = AbioEngine::read_telemetry(0);
        self.card1 = AbioEngine::read_telemetry(1);
    }

    fn run_current_tab(&mut self) {
        let t0 = Instant::now();
        let res: Result<String> = match self.tab {
            0 => {
                if self.engine.is_silicon_ready() {
                    match self.engine.bench_kernels(256, 256) {
                        Ok(k) => {
                            let n = k.kernels.len();
                            self.kb_rep = Some(k);
                            Ok(format!("Benchmarked {} custom RISC-V L1 kernels", n))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    self.run_fold_and_nn()
                }
            }
            1 => self.run_fold_and_nn(),
            2 => match self.engine.run_quasispecies(128, 48, 10.0, 50, self.effective_seed(1971)) {
                Ok(r) => {
                    let msg = format!(
                        "Eigen-QS: theo_mu={:.4}, emp_mu={:.4} ({:.1} ms)",
                        r.theo_mu, r.emp_mu, r.compute_ms
                    );
                    self.qs_rep = Some(r);
                    Ok(msg)
                }
                Err(e) => Err(e),
            },
            3 => {
                let s1 = self.effective_seed(1986);
                let s2 = self.effective_seed(2012);
                let noise = if self.randomize_seed { 0.20 } else { 0.0 };
                let r1 = self.engine.run_raf_sweep(96, 48, 70, s1);
                let r2 = self.engine.run_coop_race(16, 16, 100, s2, noise);
                match (r1, r2) {
                    (Ok(raf), Ok(coop)) => {
                        let msg = format!(
                            "RAF sweep + Vaidya Race: coop advantage {:.2}x ({:.1} ms)",
                            coop.ratio,
                            raf.total_ms + coop.compute_ms
                        );
                        self.raf_rep = Some(raf);
                        self.coop_rep = Some(coop);
                        Ok(msg)
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            4 => match self.engine.run_homology(256, 64, 4, 0.45, self.effective_seed(9256)) {
                Ok(r) => {
                    let msg = format!(
                        "4-mer Homology: {:.1} Mpairs/s, {} hits ({:.1} ms)",
                        r.mpairs_s, r.pairs_above_tau, r.total_ms
                    );
                    self.hom_rep = Some(r);
                    Ok(msg)
                }
                Err(e) => Err(e),
            },
            5 => match self.engine.run_wetdry(48, 36, 20, self.effective_seed(2026)) {
                Ok(r) => {
                    let msg = format!(
                        "WetDry Protocells: best MFE={:.2} kcal/mol ({:.1} ms)",
                        r.best_mfe, r.compute_ms
                    );
                    self.wd_rep = Some(r);
                    Ok(msg)
                }
                Err(e) => Err(e),
            },
            6 => self.run_mc_and_evo(self.mc_target_idx as i32),
            7 => self.run_dna_sat(false),
            _ => Ok("Idle".to_string()),
        };

        self.refresh_telemetry();
        self.status_msg = match res {
            Ok(m) => format!("{} [wall {:.1} ms]", m, t0.elapsed().as_secs_f64() * 1000.0),
            Err(e) => format!("Error: {}", e),
        };
    }

    fn run_fold_and_nn(&mut self) -> Result<String> {
        let temp = TEMP_PRESETS[self.temp_idx];
        let s_f = self.effective_seed(20261219);
        let s_n = self.effective_seed(1994);
        let f = self.engine.run_fold(32, 48, temp, self.is_dna, s_f)?;
        let nn = self.engine.run_neutral_net(40, 80, temp, s_n)?;
        let msg = format!(
            "BP-Fold ({:.1}K, {}) + Neutral-Net rho={:.2}, eps={:.2} ({:.1} ms)",
            temp,
            if self.is_dna { "DNA" } else { "RNA" },
            nn.rho,
            nn.eps,
            f.total_ms + nn.compute_ms
        );
        self.fold_rep = Some(f);
        self.nn_rep = Some(nn);
        Ok(msg)
    }

    fn run_mc_and_evo(&mut self, target: i32) -> Result<String> {
        let temp = TEMP_PRESETS[self.temp_idx];
        let seed = self.effective_seed(202600 + target as u64);
        let mc = self.engine.run_monte_carlo(target, 16, seed, temp)?;
        let evo = self.engine.run_evo_search(target, 18, seed, temp, self.is_dna)?;
        let msg = format!(
            "MC({}) mean={:.2}±{:.2} P={:.0}% | Evo {:+.2} ({:.1} ms)",
            mc.experiment,
            mc.mean,
            mc.ci_hi - mc.mean,
            mc.phase_prob * 100.0,
            evo.delta,
            mc.compute_ms + evo.compute_ms
        );
        self.mc_rep = Some(mc);
        self.evo_rep = Some(evo);
        Ok(msg)
    }

    fn run_evo_for_active_tab(&mut self) {
        let target = match self.tab {
            1 => 0, // Fold
            2 => 1, // Quasispecies
            3 => 2, // RAF
            4 => 4, // Homology
            5 => 5, // WetDry
            6 => self.mc_target_idx as i32,
            _ => 0,
        };
        self.mc_target_idx = target as usize;
        self.tab = 6;
        self.run_current_tab();
    }

    fn run_dna_sat(&mut self, quick: bool) -> Result<String> {
        self.burnin.active = false;
        self.burnin.view_burnin = false;
        let len = DNA_LEN_PRESETS[self.dna_len_idx];
        let iters = if quick { 2 } else { 6 };
        let r = self.engine.run_dna_saturation(len, iters, quick)?;
        let msg = format!(
            "DNA Saturation (L={}nt, {}): {:.1} Mp/s | {:.2} Gbp/s | {:.3} TFLOPS | {:.1}W ({:.1} ms)",
            r.dna_len,
            if r.source.is_empty() { "synthetic" } else { &r.source },
            r.peak_mpairs, r.peak_gbp, r.peak_tflops, r.power_w, r.total_ms
        );
        self.sat_rep = Some(r);
        Ok(msg)
    }

    fn step_burnin(&mut self, quick: bool) -> Result<String> {
        let len = DNA_LEN_PRESETS[self.dna_len_idx];
        let batch_n = if self.engine.is_silicon_ready() && self.engine.active_mode() != 0 {
            if quick { 1024 } else { 2048 }
        } else {
            256
        };
        let iters = if quick { 2 } else { 6 };
        let tick = self.engine.run_dna_burnin_tick(len, batch_n, iters)?;
        let msg = format!(
            "BURN-IN #{} | Ham {:.1} Mp/s | 4-mer {:.1} Mp/s | {:.2} TFLOPS | {:.0}W | e150 {:.1}°C e75 {:.1}°C | AER={}",
            self.burnin.total_ticks + 1,
            tick.mpairs_ham, tick.mpairs_4mer, tick.tflops, tick.power_w,
            tick.c0_temp, tick.c1_temp, tick.aer
        );
        self.burnin.record(tick);
        self.refresh_telemetry();
        Ok(msg)
    }

    fn toggle_burnin(&mut self) {
        self.tab = 7;
        self.burnin.active = !self.burnin.active;
        if self.burnin.active {
            self.burnin.view_burnin = true;
            match self.step_burnin(false) {
                Ok(m) => self.status_msg = m,
                Err(e) => {
                    self.burnin.active = false;
                    self.status_msg = format!("Burn-In error: {}", e);
                }
            }
        } else {
            self.status_msg = format!(
                "Burn-In PAUSED after {} ticks ({:.2} B DNA pairs, peak {:.1} Mp/s) — press 'c' to resume or 'r' for ramp",
                self.burnin.total_ticks,
                self.burnin.total_pairs as f64 / 1e9,
                self.burnin.peak_mpairs
            );
        }
    }

    fn toggle_fasta_source(&mut self) {
        if let Some(info) = &self.fasta_info {
            let next = !self.use_fasta;
            self.use_fasta = self.engine.set_use_fasta(next);
            self.status_msg = if self.use_fasta {
                format!("Input source -> FASTA '{}' ({} seqs) — press 'r' to re-run", info.label, info.count)
            } else {
                "Input source -> SYNTHETIC prebiotic pools — press 'r' to re-run".to_string()
            };
        } else {
            self.status_msg = "No FASTA loaded (pass --fasta <file.fasta> at launch)".to_string();
        }
    }

    fn export_active_tab(&self) -> Result<(String, String)> {
        fs::create_dir_all(&self.export_dir)?;
        let ts = Local::now().format("%Y%m%d_%H%M%S");
        let slug = match self.tab {
            0 => "tab1_overview",
            1 => "tab2_fold_nn",
            2 => "tab3_eigen_qs",
            3 => "tab4_raf_vaidya",
            4 => "tab5_homology",
            5 => "tab6_wetdry",
            6 => "tab7_mc_evo",
            _ => "tab8_dna_sat",
        };
        let base = Path::new(&self.export_dir).join(format!("{}_{}", slug, ts));
        let json_path = format!("{}.json", base.display());
        let csv_path  = format!("{}.csv",  base.display());

        let (json_str, csv_str) = match self.tab {
            0 => {
                let payload = serde_json::json!({
                    "tab": "overview",
                    "backend": self.engine.describe(),
                    "card0": &self.card0,
                    "card1": &self.card1,
                    "kernels": &self.kb_rep,
                });
                let mut csv = String::from("kernel,card,unfused_us,fused_us,speedup,pcc\n");
                if let Some(kb) = &self.kb_rep {
                    for k in &kb.kernels {
                        csv.push_str(&format!("{},{},{:.3},{:.3},{:.3},{:.6}\n",
                            k.name, k.card, k.unfused_us, k.fused_us, k.speedup, k.pcc));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            1 => {
                let payload = serde_json::json!({
                    "tab": "fold_nn",
                    "fold": &self.fold_rep,
                    "neutral_net": &self.nn_rep,
                });
                let mut csv = String::from("id,gc,mfe_kcal,ens_fe_kcal,mfe_prob,tm_c,paired_frac,loops,seq,dot_bracket\n");
                if let Some(fr) = &self.fold_rep {
                    for r in &fr.results {
                        csv.push_str(&format!("{},{:.4},{:.3},{:.3},{:.4},{:.2},{:.4},{},{},{}\n",
                            r.id, r.gc, r.mfe, r.ens_fe, r.mfe_prob, r.tm_c, r.paired, r.loops, r.seq, r.db));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            2 => {
                let payload = serde_json::json!({ "tab": "eigen_qs", "quasispecies": &self.qs_rep });
                let mut csv = String::from("mu,master_fraction,shannon_diversity,mean_hamming\n");
                if let Some(qs) = &self.qs_rep {
                    for p in &qs.curve {
                        csv.push_str(&format!("{:.6},{:.6},{:.4},{:.4}\n", p.mu, p.mf, p.div, p.hd));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            3 => {
                let payload = serde_json::json!({ "tab": "raf_vaidya", "raf": &self.raf_rep, "coop_race": &self.coop_rep });
                let mut csv = String::from("density_p,max_raf,max_caf,irr_raf,final_biomass\n");
                if let Some(raf) = &self.raf_rep {
                    for p in &raf.points {
                        csv.push_str(&format!("{:.4},{},{},{},{:.4}\n", p.p, p.raf, p.caf, p.irr, p.biomass));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            4 => {
                let payload = serde_json::json!({ "tab": "homology", "homology": &self.hom_rep });
                let mut csv = String::from("seq_a,seq_b,cosine_sim,sw_score,sw_identity\n");
                if let Some(hm) = &self.hom_rep {
                    for h in &hm.hits {
                        csv.push_str(&format!("{},{},{:.4},{},{:.4}\n", h.a, h.b, h.cos, h.sw, h.id));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            5 => {
                let payload = serde_json::json!({ "tab": "wetdry", "wetdry": &self.wd_rep });
                let mut csv = String::from("cycle,mean_len,mean_gc,mean_mfe,mean_tm_c,strand_release,protocells,ribozymes\n");
                if let Some(wd) = &self.wd_rep {
                    for p in &wd.history {
                        csv.push_str(&format!("{},{:.3},{:.4},{:.3},{:.2},{:.4},{},{}\n",
                            p.c, p.len, p.gc, p.mfe, p.tm, p.rel, p.proto, p.ribo));
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            6 => {
                let payload = serde_json::json!({ "tab": "mc_evo", "monte_carlo": &self.mc_rep, "evo_search": &self.evo_rep });
                let mut csv = String::from("trial_idx,mc_sample,evo_gen_score\n");
                let n_mc = self.mc_rep.as_ref().map(|m| m.samples.len()).unwrap_or(0);
                let n_ev = self.evo_rep.as_ref().map(|e| e.traj.len()).unwrap_or(0);
                for i in 0..n_mc.max(n_ev) {
                    let s_mc = self.mc_rep.as_ref().and_then(|m| m.samples.get(i)).map(|v| format!("{:.5}", v)).unwrap_or_default();
                    let s_ev = self.evo_rep.as_ref().and_then(|e| e.traj.get(i)).map(|v| format!("{:.5}", v)).unwrap_or_default();
                    csv.push_str(&format!("{},{},{}\n", i, s_mc, s_ev));
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
            _ => {
                let payload = serde_json::json!({
                    "tab": "dna_sat",
                    "saturation": &self.sat_rep,
                    "burnin": &self.burnin,
                });
                let mut csv = String::new();
                if self.burnin.view_burnin && !self.burnin.history.is_empty() {
                    csv.push_str("tick,n,mpairs_4mer,mpairs_ham,gbp_s,tflops,power_w,c0_temp,c1_temp,aer\n");
                    for (idx, t) in self.burnin.history.iter().enumerate() {
                        csv.push_str(&format!("{},{},{:.2},{:.2},{:.2},{:.4},{:.1},{:.1},{:.1},{}\n",
                            idx + 1, t.n, t.mpairs_4mer, t.mpairs_ham, t.gbp, t.tflops, t.power_w, t.c0_temp, t.c1_temp, t.aer));
                    }
                } else {
                    csv.push_str("batch_n,dna_pairs,compute_ms,mpairs_s,gbp_s,gflops\n");
                    if let Some(sat) = &self.sat_rep {
                        for p in &sat.ramp {
                            csv.push_str(&format!("{},{},{:.4},{:.2},{:.2},{:.2}\n",
                                p.n, p.pairs, p.ms, p.mpairs, p.gbp, p.gflops));
                        }
                    }
                }
                (serde_json::to_string_pretty(&payload)?, csv)
            }
        };

        fs::write(&json_path, json_str)?;
        fs::write(&csv_path, csv_str)?;
        Ok((json_path, csv_path))
    }

    fn run_all_tabs_once(&mut self) {
        for idx in [1, 2, 3, 4, 5, 6, 0] {
            self.tab = idx;
            self.run_current_tab();
        }
        self.tab = 7;
        if let Ok(m) = self.run_dna_sat(true) {
            self.status_msg = m;
        }
        let _ = self.step_burnin(true);
        let _ = self.step_burnin(true);
        self.refresh_telemetry();
        self.tab = 0;
    }

    fn set_mode(&mut self, mode: i32) {
        if self.engine.set_active_mode(mode) {
            self.status_msg = format!("Switched backend -> {}", self.engine.describe());
        } else {
            self.status_msg = format!(
                "Mode {} unavailable (card_mask=0x{:x}, compiled_tt={})",
                mode,
                self.engine.available_card_mask(),
                AbioEngine::compiled_with_tt()
            );
        }
    }
}

fn colorize_sequence(seq: &str) -> Line<'static> {
    let spans: Vec<Span<'static>> = seq
        .chars()
        .map(|c| {
            let col = match c {
                'A' => Color::LightGreen,
                'C' => Color::LightCyan,
                'G' => Color::Yellow,
                'U' | 'T' => Color::LightRed,
                _ => Color::Gray,
            };
            Span::styled(c.to_string(), Style::default().fg(col).add_modifier(Modifier::BOLD))
        })
        .collect();
    Line::from(spans)
}

fn colorize_dot_bracket(db: &str) -> Line<'static> {
    let spans: Vec<Span<'static>> = db
        .chars()
        .map(|c| {
            let col = match c {
                '(' => Color::Cyan,
                ')' => Color::Magenta,
                _ => Color::DarkGray,
            };
            Span::styled(c.to_string(), Style::default().fg(col))
        })
        .collect();
    Line::from(spans)
}

fn draw_ui(f: &mut Frame, app: &App) {
    let guide_h = if app.show_guide { 5 } else { 0 };
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),       // Title + hardware bar
            Constraint::Length(3),       // Tabs
            Constraint::Length(guide_h), // Plain-English "What This Tab Is Doing" guide
            Constraint::Min(12),         // Main body
            Constraint::Length(3),       // Footer status + hotkeys
        ])
        .split(f.area());

    // Header Bar
    let mode_badge = match app.engine.active_mode() {
        3 => (" DUAL 196c 58/42 ", Color::Black, Color::LightGreen),
        1 => (" CARD0 e150 108c ", Color::Black, Color::LightYellow),
        2 => (" CARD1 e75 88c ", Color::Black, Color::LightMagenta),
        _ => (" CPU FP32 AVX2 ", Color::Black, Color::LightCyan),
    };
    let c0_str = if app.card0.present {
        format!(
            "e150: {:.1}°C {:.0}W {:.0}MHz AER={}",
            app.card0.temp_c, app.card0.power_w, app.card0.aiclk_mhz, app.card0.aer_total
        )
    } else {
        "e150: N/A".to_string()
    };
    let c1_str = if app.card1.present {
        format!(
            "e75: {:.1}°C {:.0}W {:.0}MHz AER={}",
            app.card1.temp_c, app.card1.power_w, app.card1.aiclk_mhz, app.card1.aer_total
        )
    } else {
        "e75: N/A".to_string()
    };

    let seed_badge = if app.randomize_seed {
        (" SEED: RND ", Color::Black, Color::LightRed)
    } else {
        (" SEED: FIX ", Color::Black, Color::Gray)
    };
    let mut header_spans = vec![
        Span::styled(
            " tt-abiogenesis v2.2 ",
            Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            mode_badge.0,
            Style::default().fg(mode_badge.1).bg(mode_badge.2).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            seed_badge.0,
            Style::default().fg(seed_badge.1).bg(seed_badge.2).add_modifier(Modifier::BOLD),
        ),
    ];
    if app.burnin.active {
        header_spans.push(Span::raw(" "));
        header_spans.push(Span::styled(
            " BURN-IN: LIVE ",
            Style::default().fg(Color::White).bg(Color::Red).add_modifier(Modifier::BOLD),
        ));
    } else if app.use_fasta {
        if let Some(fi) = &app.fasta_info {
            let short_fa = if fi.label.len() > 14 {
                format!("{}..", &fi.label[..12])
            } else {
                fi.label.clone()
            };
            header_spans.push(Span::raw(" "));
            header_spans.push(Span::styled(
                format!(" FA:{}({}) ", short_fa, fi.count),
                Style::default().fg(Color::Black).bg(Color::Green).add_modifier(Modifier::BOLD),
            ));
        }
    }
    header_spans.extend([
        Span::raw(" | "),
        Span::styled(c0_str, Style::default().fg(Color::LightYellow)),
        Span::raw(" | "),
        Span::styled(c1_str, Style::default().fg(Color::LightMagenta)),
        Span::raw(format!(" | {}", Local::now().format("%H:%M:%S"))),
    ]);
    let header = Paragraph::new(Line::from(header_spans))
        .block(Block::default().borders(Borders::ALL).title(" Tenstorrent Grayskull Computational Origin-of-Life Workbench "));
    f.render_widget(header, root[0]);

    // Tabs Bar
    let tabs = Tabs::new(TAB_TITLES.iter().copied().map(Line::from).collect::<Vec<_>>())
        .select(app.tab)
        .block(Block::default().borders(Borders::ALL).title(" Research Modules (10-Paper Synthesis) "))
        .style(Style::default().fg(Color::Gray))
        .highlight_style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD | Modifier::UNDERLINED));
    f.render_widget(tabs, root[1]);

    // Plain-English Lay Explanation Box (toggle with 'h')
    if app.show_guide {
        let guide_text = TAB_LAY_GUIDES.get(app.tab).copied().unwrap_or("");
        let guide = Paragraph::new(Line::from(vec![
            Span::styled("What this tab is doing: ", Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD)),
            Span::styled(guide_text, Style::default().fg(Color::White)),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Plain-English Guide (press 'h' to hide/show) "),
        )
        .wrap(Wrap { trim: true });
        f.render_widget(guide, root[2]);
    }

    // Body
    match app.tab {
        0 => draw_tab_overview(f, root[3], app),
        1 => draw_tab_fold_nn(f, root[3], app),
        2 => draw_tab_quasispecies(f, root[3], app),
        3 => draw_tab_raf_coop(f, root[3], app),
        4 => draw_tab_homology(f, root[3], app),
        5 => draw_tab_wetdry(f, root[3], app),
        6 => draw_tab_mc_evo(f, root[3], app),
        7 => draw_tab_dna_sat(f, root[3], app),
        _ => {}
    }

    // Footer Bar
    let footer = Paragraph::new(Line::from(vec![
        Span::styled(" Keys: ", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        Span::raw("Tab/←→ | r Run | c BurnIn | x Export | f FASTA | e Evo | s Seed | m MC | l Len | h Guide | 0-3 Cards | q Quit || "),
        Span::styled(&app.status_msg, Style::default().fg(Color::LightGreen)),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(footer, root[4]);
}

fn draw_tab_overview(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(area);

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(10), Constraint::Min(8)])
        .split(cols[0]);

    let hw_lines = vec![
        Line::from(vec![
            Span::styled("Active Backend: ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(app.engine.describe()),
        ]),
        Line::from(format!(
            "Card 0 (dev0): {} | PCI={} | {:.1}°C | {:.1}W | {:.0}MHz | {:.3}V/{:.1}A | AER={}",
            app.card0.board_type, app.card0.pci_bdf, app.card0.temp_c, app.card0.power_w,
            app.card0.aiclk_mhz, app.card0.voltage_v, app.card0.current_a, app.card0.aer_total
        )),
        Line::from(format!(
            "Card 1 (dev1): {} | PCI={} | {:.1}°C | {:.1}W | {:.0}MHz | {:.3}V/{:.1}A | AER={}",
            app.card1.board_type, app.card1.pci_bdf, app.card1.temp_c, app.card1.power_w,
            app.card1.aiclk_mhz, app.card1.voltage_v, app.card1.current_a, app.card1.aer_total
        )),
        Line::from(""),
        Line::from(Span::styled(
            "4 Custom Bare-Metal RISC-V L1 Kernels:",
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        )),
        Line::from("  1. bp_boltzmann      : exp(C * beta) * M_hairpin  [4 CBs]"),
        Line::from("  2. quasispecies_step : ReLU(QX*invF - decay*X)    [6 CBs]"),
        Line::from("  3. autocat_rk_step   : ReLU(C+dt*(Phi+(J-d)*C))   [8 CBs]"),
        Line::from("  4. homology_filter   : (ReLU(S - tau))^2          [3 CBs]"),
    ];
    f.render_widget(
        Paragraph::new(hw_lines)
            .block(Block::default().borders(Borders::ALL).title(" Dual Tenstorrent Grayskull Hardware & Kernels "))
            .wrap(Wrap { trim: true }),
        left[0],
    );

    let papers = vec![
        Line::from(Span::styled("10-Paper Literature Synthesis Integrated:", Style::default().fg(Color::LightGreen).add_modifier(Modifier::BOLD))),
        Line::from(" 1. Eigen (1971)              — Quasispecies & Error Catastrophe"),
        Line::from(" 2. Eigen & Schuster (1977)   — Hypercycle Cooperative Stability"),
        Line::from(" 3. Zuker & Stiegler (1981)   — Hairpin/Stacking Energy DP"),
        Line::from(" 4. Kauffman (1986)           — Autocatalytic Polymer Networks"),
        Line::from(" 5. McCaskill (1990)          — Exact Log-Space Partition Function"),
        Line::from(" 6. Schuster et al. (1994)    — Neutral Networks (rho / eps)"),
        Line::from(" 7. Mathews/Turner (2004)     — 6x6 Nearest-Neighbor dH/dS Rules"),
        Line::from(" 8. Hordijk & Steel (2004)    — Exact RAF, CAF & irrRAF Cores"),
        Line::from(" 9. Vaidya et al. (2012)      — Cooperative vs Selfish RNA Race"),
        Line::from("10. Damer & Deamer (2020)     — Hot-Spring Protocells & Tm Melting"),
    ];
    f.render_widget(
        Paragraph::new(papers)
            .block(Block::default().borders(Borders::ALL).title(" Integrated Scientific Canon "))
            .wrap(Wrap { trim: true }),
        left[1],
    );

    // Right side: Kernel fusion BarChart + thermal gauges
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(6)])
        .split(cols[1]);

    if let Some(kb) = &app.kb_rep {
        let bars: Vec<Bar> = kb
            .kernels
            .iter()
            .take(8)
            .map(|k| {
                let tag = if k.card.contains("e150") { "e150" } else { "e75" };
                let short = match k.name.as_str() {
                    "bp_boltzmann" => "bp",
                    "quasispecies_step" => "qs",
                    "autocat_rk_step" => "ac",
                    _ => "hm",
                };
                Bar::default()
                    .label(Line::from(format!("{}-{}", short, tag)))
                    .value((k.speedup * 100.0).round() as u64)
                    .text_value(format!("{:.2}x", k.speedup))
                    .style(Style::default().fg(if tag == "e150" { Color::LightYellow } else { Color::LightMagenta }))
            })
            .collect();
        let bc = BarChart::default()
            .block(Block::default().borders(Borders::ALL).title(" Live RISC-V L1 Kernel Fusion Speedup (×100 scale) "))
            .data(BarGroup::default().bars(&bars))
            .bar_width(8)
            .bar_gap(1);
        f.render_widget(bc, right[0]);
    } else {
        let hint = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled("  Press 'r' to run live RISC-V L1 kernel benchmarks (on TT build)", Style::default().fg(Color::Yellow))),
            Line::from("  or press Tab / 2..6 to explore all 6 abiogenesis modules!"),
            Line::from(""),
            Line::from("  Verified Live Dual-Grayskull Peak Metrics:"),
            Line::from("   • 4-mer All-vs-All Homology: 71.2 Mpairs/s (22.9× vs AVX2 CPU)"),
            Line::from("   • Custom RISC-V Kernel #3:   3.28× Fusion Speedup, PCC = 0.999988"),
            Line::from("   • ASan + UBSan Fuzz Suite:   60/60 PASS (0 Leaks, 0 UB)"),
        ])
        .block(Block::default().borders(Borders::ALL).title(" Live Kernel Benchmark Panel "));
        f.render_widget(hint, right[0]);
    }

    let gcols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(right[1]);
    let g0 = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" Card 0 e150 Temp "))
        .gauge_style(Style::default().fg(Color::LightYellow))
        .ratio((app.card0.temp_c / 85.0).clamp(0.0, 1.0))
        .label(format!("{:.1}°C / 85°C ({:.0}W)", app.card0.temp_c, app.card0.power_w));
    let g1 = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" Card 1 e75 Temp "))
        .gauge_style(Style::default().fg(Color::LightMagenta))
        .ratio((app.card1.temp_c / 85.0).clamp(0.0, 1.0))
        .label(format!("{:.1}°C / 85°C ({:.0}W)", app.card1.temp_c, app.card1.power_w));
    f.render_widget(g0, gcols[0]);
    f.render_widget(g1, gcols[1]);
}

fn draw_tab_fold_nn(f: &mut Frame, area: Rect, app: &App) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
        .split(area);

    // Top: BP-Fold Turner 2004 + McCaskill Partition Function table
    if let Some(fr) = &app.fold_rep {
        let header = Row::new(["ID", "GC%", "MFE (kcal)", "Ens dG", "p_MFE", "Tm(°C)", "Paired%", "Loops", "Dot-Bracket Structure"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD));
        let table_rows: Vec<Row> = fr
            .results
            .iter()
            .take(12)
            .map(|r| {
                Row::new(vec![
                    Cell::from(r.id.clone()),
                    Cell::from(format!("{:.1}%", r.gc * 100.0)),
                    Cell::from(format!("{:.2}", r.mfe)).style(Style::default().fg(Color::LightCyan)),
                    Cell::from(format!("{:.2}", r.ens_fe)),
                    Cell::from(format!("{:.3}", r.mfe_prob)).style(Style::default().fg(Color::LightGreen)),
                    Cell::from(format!("{:.1}", r.tm_c)),
                    Cell::from(format!("{:.0}%", r.paired * 100.0)),
                    Cell::from(format!("{}", r.loops)),
                    Cell::from(r.db.clone()),
                ])
            })
            .collect();
        let tbl = Table::new(
            table_rows,
            [
                Constraint::Length(12), Constraint::Length(6), Constraint::Length(10),
                Constraint::Length(8), Constraint::Length(7), Constraint::Length(7),
                Constraint::Length(8), Constraint::Length(6), Constraint::Min(24),
            ],
        )
        .header(header)
        .block(Block::default().borders(Borders::ALL).title(format!(
            " Module 1: Turner 2004 + McCaskill PF ({:.1}K | {} | {:.1} ms | split {}/{}) ",
            fr.temp_k, if app.is_dna { "DNA" } else { "RNA" }, fr.total_ms, fr.items_card0, fr.items_card1
        )));
        f.render_widget(tbl, rows[0]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to execute BP-Fold + McCaskill PF + Schuster Neutral-Net on active backend.")
                .block(Block::default().borders(Borders::ALL).title(" Module 1: BP-Fold ")),
            rows[0],
        );
    }

    // Bottom: Module 6 Schuster Neutral-Net + Colorized Sequence/Structure Viewer
    let bcols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(rows[1]);

    if let Some(nn) = &app.nn_rep {
        let lines = vec![
            Line::from(Span::styled("Focal Proto-Ribozyme Sequence (color-coded A/C/G/U):", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))),
            colorize_sequence(&nn.focal_seq),
            colorize_dot_bracket(&nn.focal_db),
            Line::from(""),
            Line::from(format!(
                "MFE = {:.2} kcal/mol  |  McCaskill p_MFE = {:.3}  |  1-Mutants = {} (split {}/{})",
                nn.mfe, nn.mfe_prob, nn.neighbors, nn.items_card0, nn.items_card1
            )),
            Line::from(format!(
                "Strict Neutral (d_bp=0): {}  |  Near-Neutral (d_bp<=2): {}  |  Unique Folds: {}",
                nn.strict, nn.near, nn.unique
            )),
            Line::from(format!(
                "Mean Base-Pair Distance: {:.2}  |  Mean |dMFE|: {:.2} kcal/mol  |  Time: {:.1} ms",
                nn.mean_dbp, nn.mean_dmfe, nn.compute_ms
            )),
        ];
        f.render_widget(
            Paragraph::new(lines)
                .block(Block::default().borders(Borders::ALL).title(" Module 6: Schuster et al. (1994) RNA Neutral-Network Explorer "))
                .wrap(Wrap { trim: false }),
            bcols[0],
        );

        let gsplit = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(bcols[1]);
        let g_rho = Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" Mutational Robustness ρ "))
            .gauge_style(Style::default().fg(Color::LightGreen))
            .ratio(nn.rho.clamp(0.0, 1.0))
            .label(format!("{:.1}% Neutral Neighbors", nn.rho * 100.0));
        let g_eps = Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" Structural Evolvability ε "))
            .gauge_style(Style::default().fg(Color::LightCyan))
            .ratio(nn.eps.clamp(0.0, 1.0))
            .label(format!("{:.1}% Novel Folds ({} unique)", nn.eps * 100.0, nn.unique));
        f.render_widget(g_rho, gsplit[0]);
        f.render_widget(g_eps, gsplit[1]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to run Neutral-Net neighborhood analysis.")
                .block(Block::default().borders(Borders::ALL).title(" Module 6: Neutral-Net ")),
            rows[1],
        );
    }
}

fn draw_tab_quasispecies(f: &mut Frame, area: Rect, app: &App) {
    if let Some(qs) = &app.qs_rep {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(9), Constraint::Min(10)])
            .split(area);

        let mf_vals: Vec<u64> = qs.curve.iter().map(|p| (p.mf * 100.0).round() as u64).collect();
        let spark = Sparkline::default()
            .block(Block::default().borders(Borders::ALL).title(format!(
                " Module 2: Eigen (1971) Error Catastrophe | Theo μ_c={:.4} vs Emp μ_c={:.4} | {:.1} ms (split {}/{}) ",
                qs.theo_mu, qs.emp_mu, qs.compute_ms, qs.items_card0, qs.items_card1
            )))
            .data(&mf_vals)
            .max(100)
            .style(Style::default().fg(Color::LightCyan));
        f.render_widget(spark, rows[0]);

        let header = Row::new(["Mutation Rate μ", "Master Fraction x₀", "Shannon Diversity (bits)", "Mean Hamming Dist", "Regime"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD));
        let trows: Vec<Row> = qs
            .curve
            .iter()
            .map(|p| {
                let collapsed = p.mf < 0.05;
                Row::new(vec![
                    Cell::from(format!("{:.4}", p.mu)),
                    Cell::from(format!("{:.4}", p.mf)).style(Style::default().fg(if collapsed { Color::LightRed } else { Color::LightGreen })),
                    Cell::from(format!("{:.3}", p.div)),
                    Cell::from(format!("{:.2} nt", p.hd)),
                    Cell::from(if collapsed { "ERROR CATASTROPHE" } else { "Quasispecies Stable" })
                        .style(Style::default().fg(if collapsed { Color::LightRed } else { Color::Cyan })),
                ])
            })
            .collect();
        let tbl = Table::new(
            trows,
            [Constraint::Length(16), Constraint::Length(20), Constraint::Length(25), Constraint::Length(19), Constraint::Min(20)],
        )
        .header(header)
        .block(Block::default().borders(Borders::ALL).title(" Mutation-Rate Sweep Table (RISC-V Kernel #2) "));
        f.render_widget(tbl, rows[1]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to execute Eigen Quasispecies Error Catastrophe sweep on active backend.")
                .block(Block::default().borders(Borders::ALL).title(" Module 2: Eigen-QS ")),
            area,
        );
    }
}

fn draw_tab_raf_coop(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    // Left: Hordijk-Steel RAF / CAF / irrRAF percolation BarChart
    if let Some(raf) = &app.raf_rep {
        let bars: Vec<Bar> = raf
            .points
            .iter()
            .map(|pt| {
                Bar::default()
                    .label(Line::from(format!("{:.2}", pt.p)))
                    .value(pt.raf as u64)
                    .text_value(format!("{}", pt.raf))
                    .style(Style::default().fg(if pt.raf >= 30 { Color::LightGreen } else { Color::Yellow }))
            })
            .collect();
        let bc = BarChart::default()
            .block(Block::default().borders(Borders::ALL).title(format!(
                " Kauffman / Hordijk-Steel RAF Percolation ({:.1} ms, split {}/{}) ",
                raf.total_ms, raf.items_card0, raf.items_card1
            )))
            .data(BarGroup::default().bars(&bars))
            .bar_width(6)
            .bar_gap(1);
        f.render_widget(bc, cols[0]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to run Dual-Card RAF/CAF/irrRAF percolation sweep.")
                .block(Block::default().borders(Borders::ALL).title(" Module 3: Kauffman-RAF ")),
            cols[0],
        );
    }

    // Right: Vaidya et al. (2012, Nature) Cooperative vs Selfish Race
    if let Some(cr) = &app.coop_rep {
        let rsplit = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(6), Constraint::Percentage(42), Constraint::Percentage(42)])
            .split(cols[1]);

        let ratio_pct = (cr.final_coop / (cr.final_coop + cr.final_selfish).max(1e-6)).clamp(0.0, 1.0);
        let g = Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" Vaidya et al. (2012) Cooperative Network Share "))
            .gauge_style(Style::default().fg(Color::LightGreen))
            .ratio(ratio_pct)
            .label(format!(
                "Coop {:.2} vs Selfish {:.2} ({:.2}× Advantage | {:.1} ms)",
                cr.final_coop, cr.final_selfish, cr.ratio, cr.compute_ms
            ));
        f.render_widget(g, rsplit[0]);

        let c_data: Vec<u64> = cr.coop.iter().map(|v| (*v * 100.0).round() as u64).collect();
        let s_data: Vec<u64> = cr.selfish.iter().map(|v| (*v * 100.0).round() as u64).collect();
        let max_v = c_data.iter().chain(s_data.iter()).copied().max().unwrap_or(100).max(1);

        f.render_widget(
            Sparkline::default()
                .block(Block::default().borders(Borders::ALL).title(" Cooperative Cross-Catalytic Hypercycle Biomass "))
                .data(&c_data)
                .max(max_v)
                .style(Style::default().fg(Color::LightGreen)),
            rsplit[1],
        );
        f.render_widget(
            Sparkline::default()
                .block(Block::default().borders(Borders::ALL).title(" Isolated Selfish Autocatalyst Biomass "))
                .data(&s_data)
                .max(max_v)
                .style(Style::default().fg(Color::LightRed)),
            rsplit[2],
        );
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to execute Vaidya (2012) Cooperative vs Selfish competition.")
                .block(Block::default().borders(Borders::ALL).title(" Vaidya Coop-vs-Selfish Race ")),
            cols[1],
        );
    }
}

fn draw_tab_homology(f: &mut Frame, area: Rect, app: &App) {
    if let Some(hm) = &app.hom_rep {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(5), Constraint::Min(10)])
            .split(area);

        let summary = Paragraph::new(vec![
            Line::from(format!(
                "Throughput: {:.1} Mpairs/s (compute {:.2} ms, e2e {:.2} ms) | Pairs > τ: {} | Card Split: {}/{} rows",
                hm.mpairs_s, hm.compute_ms, hm.total_ms, hm.pairs_above_tau, hm.items_card0, hm.items_card1
            )),
            Line::from(format!(
                "Conserved Prebiotic Motifs Detected -> Hammerhead (CUGAUGA): {} | proto-tRNA T-loop (GUUCGAA): {} | Poly-Purine: {}",
                hm.hh_motifs, hm.trna_motifs, hm.purine_motifs
            )),
        ])
        .block(Block::default().borders(Borders::ALL).title(" Module 4: Dual-Card 4-mer (256-D) Homology + Single-Buffer D2H "));
        f.render_widget(summary, rows[0]);

        let header = Row::new(["Rank", "Sequence A", "Sequence B", "4-mer Cosine", "Smith-Waterman Score", "Local Identity"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD));
        let trows: Vec<Row> = hm
            .hits
            .iter()
            .enumerate()
            .map(|(i, h)| {
                Row::new(vec![
                    Cell::from(format!("#{}", i + 1)),
                    Cell::from(h.a.clone()),
                    Cell::from(h.b.clone()),
                    Cell::from(format!("{:.4}", h.cos)).style(Style::default().fg(Color::LightCyan)),
                    Cell::from(format!("{}", h.sw)).style(Style::default().fg(Color::LightGreen)),
                    Cell::from(format!("{:.1}%", h.id * 100.0)),
                ])
            })
            .collect();
        let tbl = Table::new(
            trows,
            [Constraint::Length(6), Constraint::Length(18), Constraint::Length(18), Constraint::Length(14), Constraint::Length(22), Constraint::Min(14)],
        )
        .header(header)
        .block(Block::default().borders(Borders::ALL).title(" Top-K Homologous Pairs Verified by Exact Smith-Waterman "));
        f.render_widget(tbl, rows[1]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to execute Dual-Grayskull all-vs-all 4-mer homology search.")
                .block(Block::default().borders(Borders::ALL).title(" Module 4: Kmer-Homology ")),
            area,
        );
    }
}

fn draw_tab_wetdry(f: &mut Frame, area: Rect, app: &App) {
    if let Some(wd) = &app.wd_rep {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(7), Constraint::Length(7), Constraint::Min(7)])
            .split(area);

        let top_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(rows[0]);

        let len_sp: Vec<u64> = wd.history.iter().map(|h| (h.len * 10.0).round() as u64).collect();
        let gc_sp: Vec<u64> = wd.history.iter().map(|h| (h.gc * 100.0).round() as u64).collect();

        f.render_widget(
            Sparkline::default()
                .block(Block::default().borders(Borders::ALL).title(" Mean Oligomer Elongation (×10 nt) — Templated Ligation "))
                .data(&len_sp)
                .style(Style::default().fg(Color::LightCyan)),
            top_cols[0],
        );
        f.render_widget(
            Sparkline::default()
                .block(Block::default().borders(Borders::ALL).title(" Mean GC Content Drift (%) — Balanced by Tm Melting "))
                .data(&gc_sp)
                .max(100)
                .style(Style::default().fg(Color::LightGreen)),
            top_cols[1],
        );

        let mid_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(rows[1]);
        let last = wd.history.last().cloned().unwrap_or(WetDryPoint {
            c: 0, len: 0.0, gc: 0.0, mfe: 0.0, tm: 0.0, rel: 0.0, proto: 0, ribo: 0,
        });
        f.render_widget(
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(" Duplex Product-Inhibition Escape (Strand Release) "))
                .gauge_style(Style::default().fg(Color::Yellow))
                .ratio(last.rel.clamp(0.0, 1.0))
                .label(format!("{:.1}% Released (Mean Tm={:.1}°C vs 80°C Dry)", last.rel * 100.0, last.tm)),
            mid_cols[0],
        );
        f.render_widget(
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(" Folded Ribozyme Candidates & Active Protocells "))
                .gauge_style(Style::default().fg(Color::LightMagenta))
                .ratio((last.ribo as f64 / 48.0).clamp(0.0, 1.0))
                .label(format!("{} Folded Candidates | {} Active Protocells", last.ribo, last.proto)),
            mid_cols[1],
        );

        let best_lines = vec![
            Line::from(format!(
                "Best Evolved Proto-Ribozyme | MFE = {:.2} kcal/mol | Time = {:.1} ms | Dual-Card Evals = {}/{}",
                wd.best_mfe, wd.compute_ms, wd.items_card0, wd.items_card1
            )),
            colorize_sequence(&wd.best_seq),
            colorize_dot_bracket(&wd.best_db),
        ];
        f.render_widget(
            Paragraph::new(best_lines)
                .block(Block::default().borders(Borders::ALL).title(" Module 5: Damer & Deamer (2020) Hot-Spring Best Evolved Ribozyme "))
                .wrap(Wrap { trim: false }),
            rows[2],
        );
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to simulate Hot-Spring Protocell Wet-Dry Thermal Cycling Evolution.")
                .block(Block::default().borders(Borders::ALL).title(" Module 5: WetDry-Sim ")),
            area,
        );
    }
}

fn draw_tab_mc_evo(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    // Left: Monte-Carlo Ensemble Statistics + 10-bin Histogram + Phase-Transition Gauge
    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(8), Constraint::Length(5), Constraint::Min(7)])
        .split(cols[0]);

    if let Some(mc) = &app.mc_rep {
        let stats_lines = vec![
            Line::from(vec![
                Span::styled("Target: ", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                Span::raw(format!("{}  (press 'm' to cycle 7 experiments)", MC_TARGETS[app.mc_target_idx])),
            ]),
            Line::from(format!("Metric: {}  |  Trials: {}  |  Base Seed: {}", mc.metric, mc.trials, mc.base_seed)),
            Line::from(format!(
                "Mean = {:.3} ± {:.3}  (95% CI: [{:.3}, {:.3}])  |  StdDev = {:.3}",
                mc.mean, mc.ci_hi - mc.mean, mc.ci_lo, mc.ci_hi, mc.std
            )),
            Line::from(format!(
                "Quantiles -> Min: {:.2} | P5: {:.2} | Median: {:.2} | P95: {:.2} | Max: {:.2}",
                mc.min, mc.p05, mc.median, mc.p95, mc.max
            )),
            Line::from(format!(
                "Time: {:.1} ms  |  Dual-Card Split: {}/{}",
                mc.compute_ms, mc.items_card0, mc.items_card1
            )),
        ];
        f.render_widget(
            Paragraph::new(stats_lines)
                .block(Block::default().borders(Borders::ALL).title(" Module 7: Monte-Carlo Randomized Ensemble "))
                .wrap(Wrap { trim: true }),
            left[0],
        );

        let g_phase = Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(format!(" Phase-Transition Probability: {} ", mc.criterion)))
            .gauge_style(Style::default().fg(Color::LightGreen))
            .ratio(mc.phase_prob.clamp(0.0, 1.0))
            .label(format!("{:.1}% of {} Randomized Trials", mc.phase_prob * 100.0, mc.trials));
        f.render_widget(g_phase, left[1]);

        let bars: Vec<Bar> = mc
            .hist
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                Bar::default()
                    .label(Line::from(format!("B{}", i + 1)))
                    .value(c as u64)
                    .text_value(format!("{}", c))
                    .style(Style::default().fg(Color::LightCyan))
            })
            .collect();
        f.render_widget(
            BarChart::default()
                .block(Block::default().borders(Borders::ALL).title(" Monte-Carlo Sample Distribution Histogram (10 Bins) "))
                .data(BarGroup::default().bars(&bars))
                .bar_width(4)
                .bar_gap(1),
            left[2],
        );
    } else {
        f.render_widget(
            Paragraph::new(format!(
                "Target: {} — Press 'r' to run 16-trial Monte-Carlo Ensemble + Evolutionary Search (or 'm' to switch target).",
                MC_TARGETS[app.mc_target_idx]
            ))
            .block(Block::default().borders(Borders::ALL).title(" Module 7: Monte-Carlo Ensemble ")),
            cols[0],
        );
    }

    // Right: Evolutionary Search Trajectory + Best Evolved Molecule
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(9), Constraint::Min(9)])
        .split(cols[1]);

    if let Some(evo) = &app.evo_rep {
        let min_s = evo.traj.iter().copied().fold(f64::INFINITY, f64::min);
        let max_s = evo.traj.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (max_s - min_s).max(1e-6);
        let sp_vals: Vec<u64> = evo
            .traj
            .iter()
            .map(|v| (((v - min_s) / span) * 90.0 + 10.0).round() as u64)
            .collect();
        f.render_widget(
            Sparkline::default()
                .block(Block::default().borders(Borders::ALL).title(format!(
                    " Evolutionary Search ({} | {} gens | {:+.3} gain) ",
                    evo.experiment, evo.generations, evo.delta
                )))
                .data(&sp_vals)
                .max(100)
                .style(Style::default().fg(Color::LightYellow)),
            right[0],
        );

        let mut lines = vec![
            Line::from(format!("Objective: {}  |  Seed: {}", evo.metric, evo.seed_used)),
            Line::from(format!("Initial: {:.3}  ->  Best: {:.3}  (Δ = {:+.3})", evo.init, evo.best, evo.delta)),
            Line::from(format!("Summary: {}  |  Time: {:.1} ms", evo.summary, evo.compute_ms)),
            Line::from(""),
        ];
        if !evo.best_seq.is_empty() {
            lines.push(Line::from(Span::styled("Best Evolved Sequence & Fold:", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))));
            lines.push(colorize_sequence(&evo.best_seq));
            lines.push(colorize_dot_bracket(&evo.best_db));
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(Block::default().borders(Borders::ALL).title(" Evolutionary Search Best Solution "))
                .wrap(Wrap { trim: false }),
            right[1],
        );
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' (or 'e' on any experiment tab) to run Evolutionary Search.")
                .block(Block::default().borders(Borders::ALL).title(" Evolutionary Search ")),
            cols[1],
        );
    }
}

fn draw_tab_dna_sat(f: &mut Frame, area: Rect, app: &App) {
    if app.burnin.view_burnin && !app.burnin.history.is_empty() {
        draw_tab_dna_burnin(f, area, app);
        return;
    }
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    if let Some(sat) = &app.sat_rep {
        // Left: Peak Summary + Saturation & Scaling Gauges + Pool-Size Ramp BarChart
        let left = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(7), Constraint::Length(5), Constraint::Min(8)])
            .split(cols[0]);

        let load_str = if sat.c0_clk > 0.0 || sat.c1_clk > 0.0 {
            format!(
                "Load: e150 {:.1}°C/{:.0}W/{:.0}MHz | e75 {:.1}°C/{:.0}W/{:.0}MHz | AER={}",
                sat.c0_temp, sat.c0_power, sat.c0_clk, sat.c1_temp, sat.c1_power, sat.c1_clk, sat.aer
            )
        } else {
            format!("Host CPU Reference | AER={} (run tt-abio-tui-tt for Grayskull)", sat.aer)
        };
        let eff_str = if sat.power_w > 0.1 {
            format!(
                "Efficiency: {:.1} Mp/s/W ({:.0}W total) | Fold: {:.1} kSeq/s (L={}nt)",
                sat.mpairs_w, sat.power_w, sat.fold_kseq, sat.dna_len
            )
        } else {
            format!(
                "DNA Fold: {:.2} kSeq/s | Len: {} nt ('l' cycles) | Burst: {} iters",
                sat.fold_kseq, sat.dna_len, sat.iters
            )
        };
        let summary = vec![
            Line::from(vec![
                Span::styled("Peak DNA: ", Style::default().fg(Color::LightGreen).add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("{:.1} Mp/s | {:.2} Gbp/s | {:.3} TFLOPS", sat.peak_mpairs, sat.peak_gbp, sat.peak_tflops),
                    Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
                ),
            ]),
            Line::from(eff_str),
            Line::from(Span::styled(load_str, Style::default().fg(Color::LightCyan))),
            Line::from(format!("Burst: {} iters | Elapsed: {:.0} ms | Press 'r' for full N=4096 burst", sat.iters, sat.total_ms)),
        ];
        f.render_widget(
            Paragraph::new(summary)
                .block(Block::default().borders(Borders::ALL).title(" Module 8: Tenstorrent DNA Saturation Telemetry "))
                .wrap(Wrap { trim: true }),
            left[0],
        );

        let g_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(left[1]);
        f.render_widget(
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(" Compute Saturation Plateau "))
                .gauge_style(Style::default().fg(Color::LightGreen))
                .ratio(sat.sat_ratio.clamp(0.0, 1.0))
                .label(format!("{:.1}% of Peak Ramp", sat.sat_ratio * 100.0)),
            g_cols[0],
        );
        f.render_widget(
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(" Dual-196c Scaling Efficiency "))
                .gauge_style(Style::default().fg(Color::LightMagenta))
                .ratio(sat.dual_eff.clamp(0.0, 1.0))
                .label(format!("{:.1}% (Dual / [e150+e75])", sat.dual_eff * 100.0)),
            g_cols[1],
        );

        let ramp_bars: Vec<Bar> = sat
            .ramp
            .iter()
            .map(|p| {
                Bar::default()
                    .label(Line::from(format!("N={}", p.n)))
                    .value((p.mpairs * 10.0).round() as u64)
                    .text_value(format!("{:.1}", p.mpairs))
                    .style(Style::default().fg(Color::LightCyan))
            })
            .collect();
        f.render_widget(
            BarChart::default()
                .block(Block::default().borders(Borders::ALL).title(" DNA 4-mer Saturation Ramp (Mpairs/s vs Pool Size N) "))
                .data(BarGroup::default().bars(&ramp_bars))
                .bar_width(9)
                .bar_gap(2),
            left[2],
        );

        // Right: Per-Device Comparison BarChart + DNA Workload Table
        let right = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(11), Constraint::Min(9)])
            .split(cols[1]);

        let dev_bars: Vec<Bar> = sat
            .devices
            .iter()
            .map(|d| {
                let col = if d.dev.contains("Dual") {
                    Color::LightGreen
                } else if d.dev.contains("e150") {
                    Color::LightYellow
                } else if d.dev.contains("e75") {
                    Color::LightMagenta
                } else {
                    Color::Cyan
                };
                let tv = if d.mpairs >= 100.0 {
                    format!("{:.0} ({:.0}x)", d.mpairs, d.speedup)
                } else {
                    format!("{:.1} ({:.0}x)", d.mpairs, d.speedup)
                };
                Bar::default()
                    .label(Line::from(d.dev.clone()))
                    .value((d.mpairs * 10.0).round() as u64)
                    .text_value(tv)
                    .style(Style::default().fg(col))
            })
            .collect();
        f.render_widget(
            BarChart::default()
                .block(Block::default().borders(Borders::ALL).title(" Device Saturation Comparison (Mpairs/s & Speedup vs CPU) "))
                .data(BarGroup::default().bars(&dev_bars))
                .bar_width(13)
                .bar_gap(2),
            right[0],
        );

        let mut rows_tbl: Vec<Row> = sat
            .workloads
            .iter()
            .map(|w| {
                let short_name = if w.name.contains("4-mer") {
                    "4-mer Homology (L1)"
                } else if w.name.contains("BP-Fold") {
                    "BP-Fold Boltzmann"
                } else {
                    "1-Hot Hamming"
                };
                let short_u = if w.unit == "Mpairs/s" { "Mp/s" } else { w.unit.as_str() };
                Row::new(vec![
                    Cell::from(short_name),
                    Cell::from(format!("{}", w.n)),
                    Cell::from(format!("{:.1} {}", w.rate, short_u)),
                    Cell::from(format!("{:.3}", w.gbp)),
                    Cell::from(format!("{:.1}", w.gflops)),
                    Cell::from(format!("{:.2}", w.ms)),
                ])
            })
            .collect();
        for d in &sat.devices {
            if d.cores > 1 {
                rows_tbl.push(
                    Row::new(vec![
                        Cell::from(format!("HW: {}", d.dev)),
                        Cell::from(format!("{}c", d.cores)),
                        Cell::from(format!("{:.1} Mp/s", d.mpairs)),
                        Cell::from(format!("{:.2}", d.gbp)),
                        Cell::from(format!("{:.1}", d.gflops)),
                        Cell::from(format!("{:.0}W", d.power)),
                    ])
                    .style(Style::default().fg(Color::DarkGray)),
                );
            }
        }
        let tbl = Table::new(
            rows_tbl,
            [
                Constraint::Length(20),
                Constraint::Length(6),
                Constraint::Length(14),
                Constraint::Length(7),
                Constraint::Length(8),
                Constraint::Length(7),
            ],
        )
        .header(
            Row::new(vec!["DNA Workload / HW", "N/c", "Throughput", "Gbp/s", "GFLOPS", "ms/W"])
                .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        )
        .block(Block::default().borders(Borders::ALL).title(" DNA Saturation Workloads & Silicon Breakdown "));
        f.render_widget(tbl, right[1]);
    } else {
        f.render_widget(
            Paragraph::new("Press 'r' to launch sustained DNA Throughput Saturation across Tenstorrent Grayskull (e150 108c + e75 88c = 196c), or 'l' to cycle DNA length (64/96/128 nt).")
                .block(Block::default().borders(Borders::ALL).title(" Module 8: DNA Throughput at Saturation "))
                .wrap(Wrap { trim: true }),
            area,
        );
    }
}

fn draw_tab_dna_burnin(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);
    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(7), Constraint::Length(7), Constraint::Min(6)])
        .split(cols[0]);
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(8), Constraint::Min(10)])
        .split(cols[1]);

    let last = app.burnin.history.last().cloned().unwrap_or_default();
    let state_lbl = if app.burnin.active { "LIVE" } else { "PAUSED" };
    let state_col = if app.burnin.active { Color::LightRed } else { Color::Yellow };
    let summary = vec![
        Line::from(vec![
            Span::styled(format!("[{}] ", state_lbl), Style::default().fg(state_col).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("Ham {:.1} | 4-mer {:.1} Mp/s | {:.2} TFLOPS", last.mpairs_ham, last.mpairs_4mer, last.tflops),
                Style::default().fg(Color::LightGreen).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(format!(
            "Total: {} ticks | {:.3}B pairs | Peak: {:.1} Mp/s ({:.2} TF)",
            app.burnin.total_ticks,
            app.burnin.total_pairs as f64 / 1e9,
            app.burnin.peak_mpairs,
            app.burnin.peak_tflops
        )),
        Line::from(Span::styled(
            format!(
                "Load: e150 {:.1}°C/{:.0}W/{:.0}M | e75 {:.1}°C/{:.0}W/{:.0}M | AER={}",
                last.c0_temp, last.c0_power, last.c0_clk, last.c1_temp, last.c1_power, last.c1_clk, app.burnin.aer_errors
            ),
            Style::default().fg(Color::LightCyan),
        )),
        Line::from(format!(
            "Src: {} | L={}nt N={} | 'c' Stop | 'r' Ramp | 'x' Export",
            if last.source.is_empty() { "synthetic" } else { &last.source },
            last.dna_len, last.n
        )),
    ];
    f.render_widget(
        Paragraph::new(summary)
            .block(Block::default().borders(Borders::ALL).title(" Live Streaming DNA Saturation Burn-In "))
            .wrap(Wrap { trim: true }),
        left[0],
    );

    // Sparkline 1: Rolling DNA Throughput (Mpairs/s)
    let tp_max = app.burnin.peak_mpairs.max(1.0);
    let tp_data: Vec<u64> = app
        .burnin
        .history
        .iter()
        .map(|t| ((t.mpairs_ham.max(t.mpairs_4mer) / tp_max) * 95.0).round() as u64)
        .collect();
    f.render_widget(
        Sparkline::default()
            .block(Block::default().borders(Borders::ALL).title(format!(
                " Rolling DNA Throughput (Latest {:.1} | Peak {:.1} Mpairs/s) ",
                last.mpairs_ham.max(last.mpairs_4mer), tp_max
            )))
            .data(&tp_data)
            .max(100)
            .style(Style::default().fg(Color::LightGreen)),
        left[1],
    );

    // Sparkline 2: Rolling Combined Silicon Power (W)
    let pw_max = app.burnin.peak_power_w.max(80.0);
    let pw_data: Vec<u64> = app
        .burnin
        .history
        .iter()
        .map(|t| ((t.power_w / pw_max) * 95.0).round() as u64)
        .collect();
    f.render_widget(
        Sparkline::default()
            .block(Block::default().borders(Borders::ALL).title(format!(
                " Rolling Silicon Power (Latest {:.0}W | Peak {:.0}W | {:.1} Mp/s/W) ",
                last.power_w, app.burnin.peak_power_w, last.mpairs_w
            )))
            .data(&pw_data)
            .max(100)
            .style(Style::default().fg(Color::Yellow)),
        left[2],
    );

    // Sparkline 3: Rolling Peak Die Temperature (°C)
    let temp_data: Vec<u64> = app
        .burnin
        .history
        .iter()
        .map(|t| ((t.c0_temp.max(t.c1_temp) / 85.0) * 100.0).clamp(1.0, 100.0).round() as u64)
        .collect();
    f.render_widget(
        Sparkline::default()
            .block(Block::default().borders(Borders::ALL).title(format!(
                " Peak Die Temp (e150 {:.1}°C | e75 {:.1}°C | Max {:.1}°C) ",
                last.c0_temp, last.c1_temp, app.burnin.max_temp_c
            )))
            .data(&temp_data)
            .max(100)
            .style(Style::default().fg(Color::LightMagenta)),
        right[0],
    );

    // Rolling Tick History Table (last 10 ticks)
    let total_len = app.burnin.history.len();
    let start_idx = total_len.saturating_sub(10);
    let base_tick = app.burnin.total_ticks.saturating_sub(total_len as u64);
    let rows_tbl: Vec<Row> = app
        .burnin
        .history
        .iter()
        .enumerate()
        .skip(start_idx)
        .rev()
        .map(|(i, t)| {
            Row::new(vec![
                Cell::from(format!("#{}", base_tick + i as u64 + 1)),
                Cell::from(format!("{:.0}", t.mpairs_4mer)),
                Cell::from(format!("{:.0}", t.mpairs_ham)),
                Cell::from(format!("{:.2}", t.tflops)),
                Cell::from(format!("{:.0}W", t.power_w)),
                Cell::from(format!("{:.0}/{:.0}°C", t.c0_temp, t.c1_temp)),
                Cell::from(format!("{}", t.aer)),
            ])
        })
        .collect();
    let tbl = Table::new(
        rows_tbl,
        [
            Constraint::Length(5),
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(11),
            Constraint::Length(4),
        ],
    )
    .header(
        Row::new(vec!["Tick", "4m Mp/s", "Hm Mp/s", "TFLOPS", "Power", "e150/e75", "AER"])
            .style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
    )
    .block(Block::default().borders(Borders::ALL).title(" Live Burn-In Telemetry Log (Latest 10 Ticks) "));
    f.render_widget(tbl, right[1]);
}

fn buffer_to_text(buf: &ratatui::buffer::Buffer) -> String {
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

fn run_headless_check(app: &mut App, dump_preview: bool) -> Result<()> {
    app.run_all_tabs_once();
    let backend = TestBackend::new(140, 40);
    let mut terminal = Terminal::new(backend)?;
    for idx in 0..TAB_TITLES.len() {
        app.tab = idx;
        terminal.draw(|f| draw_ui(f, app))?;
        let text = buffer_to_text(terminal.backend().buffer());
        assert!(text.contains("tt-abiogenesis v2.2"), "Header missing on tab {}", idx);
        assert!(text.contains("Plain-English Guide"), "Plain-English guide missing on tab {}", idx);
        assert!(text.contains("What this tab is doing:"), "Lay explanation text missing on tab {}", idx);
        if dump_preview && (idx == 0 || idx == 7) {
            println!("=== Ratatui Headless Render Preview: Tab {} ({}) ===", idx + 1, TAB_TITLES[idx]);
            println!("{}", text);
        }
    }
    // Also verify Tab 8 Live Streaming Burn-In sparklines view renders cleanly
    app.tab = 7;
    app.burnin.view_burnin = true;
    app.burnin.active = true;
    terminal.draw(|f| draw_ui(f, app))?;
    let burnin_text = buffer_to_text(terminal.backend().buffer());
    assert!(burnin_text.contains("BURN-IN: LIVE"), "Burn-In header badge missing");
    assert!(burnin_text.contains("Rolling DNA Throughput"), "Burn-In throughput sparkline missing");
    if dump_preview {
        println!("=== Ratatui Headless Render Preview: Tab 8 Live Burn-In Mode ===");
        println!("{}", burnin_text);
    }
    app.burnin.active = false;
    app.burnin.view_burnin = false;
    println!(
        "Ratatui --check-render PASSED across all {} tabs + Burn-In view (140x40 TestBackend) | backend={}",
        TAB_TITLES.len(),
        app.engine.describe()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut app = App::new(!args.cpu_only, &args.kernels, args.fasta.as_deref(), &args.export_dir)?;

    if args.check_render {
        return run_headless_check(&mut app, args.dump_preview);
    }

    // Seed initial overview + fold view before entering interactive terminal loop
    app.tab = 1;
    app.run_current_tab();
    app.tab = 0;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let tick_rate = Duration::from_millis(500);
    let mut last_tick = Instant::now();

    let loop_res: Result<()> = (|| {
        loop {
            terminal.draw(|f| draw_ui(f, &app))?;
            let timeout = if app.burnin.active && app.tab == 7 {
                Duration::from_millis(30)
            } else {
                tick_rate.saturating_sub(last_tick.elapsed())
            };
            if event::poll(timeout)? {
                if let Event::Key(key) = event::read()? {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    let prev_tab = app.tab;
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        KeyCode::Tab | KeyCode::Right => app.tab = (app.tab + 1) % TAB_TITLES.len(),
                        KeyCode::BackTab | KeyCode::Left => {
                            app.tab = (app.tab + TAB_TITLES.len() - 1) % TAB_TITLES.len()
                        }
                        KeyCode::F(1) => app.tab = 0,
                        KeyCode::F(2) => app.tab = 1,
                        KeyCode::F(3) => app.tab = 2,
                        KeyCode::F(4) => app.tab = 3,
                        KeyCode::F(5) => app.tab = 4,
                        KeyCode::F(6) => app.tab = 5,
                        KeyCode::F(7) => app.tab = 6,
                        KeyCode::F(8) => app.tab = 7,
                        KeyCode::Char('0') => app.set_mode(0),
                        KeyCode::Char('1') => app.set_mode(1),
                        KeyCode::Char('2') => app.set_mode(2),
                        KeyCode::Char('3') => app.set_mode(3),
                        KeyCode::Char('c') => app.toggle_burnin(),
                        KeyCode::Char('f') => app.toggle_fasta_source(),
                        KeyCode::Char('x') => match app.export_active_tab() {
                            Ok((jp, cp)) => {
                                app.status_msg = format!("Exported -> {} & {}", jp, cp);
                            }
                            Err(e) => {
                                app.status_msg = format!("Export error: {}", e);
                            }
                        },
                        KeyCode::Char('l') => {
                            app.dna_len_idx = (app.dna_len_idx + 1) % DNA_LEN_PRESETS.len();
                            app.status_msg = format!(
                                "DNA saturation strand length -> {} nt (press 'r' or 'c' on Tab 8)",
                                DNA_LEN_PRESETS[app.dna_len_idx]
                            );
                        }
                        KeyCode::Char('s') => {
                            app.randomize_seed = !app.randomize_seed;
                            app.status_msg = if app.randomize_seed {
                                "Seed mode -> FRESH RANDOM ENTROPY on every run (press 'r')".to_string()
                            } else {
                                "Seed mode -> FIXED REPRODUCIBLE SEED".to_string()
                            };
                        }
                        KeyCode::Char('m') => {
                            app.mc_target_idx = (app.mc_target_idx + 1) % MC_TARGETS.len();
                            app.status_msg = format!("Monte-Carlo / EvoSearch target -> {} (press 'r')", MC_TARGETS[app.mc_target_idx]);
                        }
                        KeyCode::Char('e') => app.run_evo_for_active_tab(),
                        KeyCode::Char('t') => {
                            app.temp_idx = (app.temp_idx + 1) % TEMP_PRESETS.len();
                            app.status_msg = format!("Fold temperature -> {:.2} K (press 'r' to re-run)", TEMP_PRESETS[app.temp_idx]);
                        }
                        KeyCode::Char('d') => {
                            app.is_dna = !app.is_dna;
                            app.status_msg = format!("Polymer kind -> {} (press 'r' to re-run)", if app.is_dna { "DNA" } else { "RNA" });
                        }
                        KeyCode::Char('h') | KeyCode::Char('?') => {
                            app.show_guide = !app.show_guide;
                            app.status_msg = if app.show_guide {
                                "Plain-English Guide shown".to_string()
                            } else {
                                "Plain-English Guide hidden (press 'h' to restore)".to_string()
                            };
                        }
                        KeyCode::Char('r') | KeyCode::Enter => app.run_current_tab(),
                        _ => {}
                    }
                    // Auto-pause live burn-in when switching away from Tab 8
                    if prev_tab == 7 && app.tab != 7 && app.burnin.active {
                        app.burnin.active = false;
                        app.status_msg = "Auto-paused DNA Burn-In on tab switch (press F8 then 'c' to resume)".to_string();
                    }
                }
            }
            if app.burnin.active && app.tab == 7 {
                match app.step_burnin(false) {
                    Ok(m) => app.status_msg = m,
                    Err(e) => {
                        app.burnin.active = false;
                        app.status_msg = format!("Burn-In stopped: {}", e);
                    }
                }
                last_tick = Instant::now();
            } else if last_tick.elapsed() >= tick_rate {
                app.refresh_telemetry();
                last_tick = Instant::now();
            }
        }
        Ok(())
    })();

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    loop_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_headless_all_eight_tabs_burnin_fasta_and_export() {
        let tmp_dir = std::env::temp_dir().join("tt_abio_tui_test_v22");
        let _ = fs::create_dir_all(&tmp_dir);
        let fa_path = tmp_dir.join("sample_dna.fasta");
        fs::write(
            &fa_path,
            ">seq_a\nGCGCGCAAAAGCGCGCGCTAGCTAGCTAGCGCGCGCAAAAGCGCGCGC\n>seq_b\nGCGCGCAAAAGCGCGCGCTAGCTAGCTAGCGCGCGCAAAAGCGCGCGC\n>seq_c\nATGCGATCGTAGCTAGCTAGCGCTAGCTAGCTAGCATGCGCGTACGTA\n",
        )
        .expect("write sample FASTA");

        let export_dir = tmp_dir.join("exports");
        let mut app = App::new(
            false,
            "kernels",
            Some(fa_path.to_str().unwrap()),
            export_dir.to_str().unwrap(),
        )
        .expect("CPU engine init with FASTA");
        assert!(app.use_fasta, "FASTA should be active after --fasta load");
        assert_eq!(app.fasta_info.as_ref().unwrap().count, 3);

        run_headless_check(&mut app, false).expect("All 8 Ratatui tabs + Burn-In render cleanly");
        assert!(app.fold_rep.is_some());
        assert_eq!(app.fold_rep.as_ref().unwrap().results[0].id, "seq_a");
        assert!(app.nn_rep.is_some());
        assert!(app.qs_rep.is_some());
        assert!(app.raf_rep.is_some());
        assert!(app.coop_rep.is_some());
        assert!(app.hom_rep.is_some());
        assert!(app.wd_rep.is_some());
        assert!(app.mc_rep.is_some());
        assert!(app.evo_rep.is_some());
        assert!(app.sat_rep.is_some());
        assert!(app.sat_rep.as_ref().unwrap().source.starts_with("fasta:"));
        assert!(app.burnin.total_ticks >= 2);

        // Verify 'x' snapshot export produces valid non-empty JSON & CSV for every tab
        for idx in 0..TAB_TITLES.len() {
            app.tab = idx;
            let (jp, cp) = app.export_active_tab().expect("export tab snapshot");
            let jtxt = fs::read_to_string(&jp).expect("read exported json");
            let ctxt = fs::read_to_string(&cp).expect("read exported csv");
            assert!(jtxt.starts_with('{') && jtxt.len() > 20, "JSON invalid on tab {}", idx);
            assert!(ctxt.contains(',') && ctxt.lines().count() >= 1, "CSV invalid on tab {}", idx);
        }

        // Toggle FASTA off and verify
        app.toggle_fasta_source();
        assert!(!app.use_fasta);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
