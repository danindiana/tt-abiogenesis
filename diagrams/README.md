# Architecture & Dataflow Diagrams (`tt-abiogenesis`)

All diagrams are provided in both **Mermaid source (`.mmd`)** and **high-resolution dark-theme PNG (`.png`)** formats, regenerated reproducibly via [`scripts/generate_diagrams.py`](../scripts/generate_diagrams.py).

| # | Diagram | Source | Rendered PNG |
|---|---------|--------|--------------|
| 01 | **Full System Architecture** (Codec, Research Engines, Dual Grayskull 196c) | [01_system_architecture.mmd](01_system_architecture.mmd) | [01_system_architecture.png](01_system_architecture.png) |
| 02 | **Dual-Grayskull 196-Core Heterogeneous Sharding** (58% e150 / 42% e75 Dual-CQ) | [02_dual_grayskull_sharding.mmd](02_dual_grayskull_sharding.mmd) | [02_dual_grayskull_sharding.png](02_dual_grayskull_sharding.png) |
| 03 | **4 Custom Bare-Metal RISC-V Tensix L1 SRAM Kernels** (`CB0..CB7` Ring Buffers) | [03_riscv_tensix_l1_kernels.mmd](03_riscv_tensix_l1_kernels.mmd) | [03_riscv_tensix_l1_kernels.png](03_riscv_tensix_l1_kernels.png) |
| 04 | **End-to-End Abiogenesis DNA/RNA Pipeline** (BP-Fold -> Eigen-QS -> RAF -> Wet-Dry) | [04_abiogenesis_research_pipeline.mmd](04_abiogenesis_research_pipeline.mmd) | [04_abiogenesis_research_pipeline.png](04_abiogenesis_research_pipeline.png) |
| 05 | **Adversarial Bug Hunt & Enhancement Sweep Loop** (ASan/UBSan + Live Silicon Fixes) | [05_verification_adversarial_loop.mmd](05_verification_adversarial_loop.mmd) | [05_verification_adversarial_loop.png](05_verification_adversarial_loop.png) |
| 06 | **10-Paper Synthesis & Ratatui Rust TUI Architecture** (C99 FFI + 6-Tab Workbench) | [06_ten_paper_ratatui_architecture.mmd](06_ten_paper_ratatui_architecture.mmd) | [06_ten_paper_ratatui_architecture.png](06_ten_paper_ratatui_architecture.png) |
