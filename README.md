# GPU-Accelerated Computational Lithography: Hotspot Detection, Hopkins TCC ILT, Fused Triton Kernels & Full-Layout GDSII

An end-to-end open-source platform bridging **semiconductor manufacturing / physical design** and **low-level GPU systems engineering**, verified on **NVIDIA T4 (`sm_75`)** and **63,606 real OpenHSDBench layout clips**:

1. **Real Foundry Hotspot Benchmarks (`OpenHSDBench`, TCAD 2026):** `ICCAD-2012` (32,566 clips) + **cross-design generalization (`via-1 → via-2`, 31,040 clips)** with imbalance-aware `FP32`/`FP16` CNN training.
2. **Hopkins TCC Partial-Coherence Optical Model:** `K=8` SVD eigen-kernels (SOCS), annular illumination ($\sigma_{\text{in}}=0.55, \sigma_{\text{out}}=0.85$), and 3-corner process-window ILT (Nominal + Defocus/Dose corners).
3. **Full-Layout `1024×1024` Tile-and-Halo Stitching Engine:** `FP16 CNN` pre-screening skips clean tiles (`4.0×` compute saved), runs overlapping `384×384` patch ILT only on flagged hotspots, removes sub-MRC specks (`−99.6%`), and exports binary **GDSII** for **KLayout**.
4. **Custom Fused Triton Kernels:** Approaching the T4's practical GDDR6 roofline (`240–248 GB/s`) — including fused **Hopkins TCC `K=8` forward (`5.65×`) and full forward+backward autograd (`3.74×`)**, bit-exact dual-pupil complex FFT multiply, and true packed **`FP4 (E2M1, group=32)`** dequant + Split-K GEMV (`2.92×` vs. cuBLAS FP16, `6.31×` vs. FP32).
5. **Edge Deployment:** `ONNX Runtime` static `INT8` PTQ (`3.85×` smaller, `1.11×` faster).

---

## Visual Results

### Custom Fused Triton Kernels Roofline (`NVIDIA T4, sm_75`)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/triton_kernels_summary.png" alt="Custom Fused Triton Kernels Summary" width="100%" />

### Hopkins TCC Partial-Coherence ILT (`K=8`, Annular, 3 Process Corners)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/hopkins_tcc_ilt_report.png" alt="Hopkins TCC Process-Window ILT Report" width="100%" />

### Full-Layout `1024×1024` Tile-and-Halo Engine (CNN Triage → Stitched ILT)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/full_layout_tcc_ilt.png" alt="Full-Layout 1024x1024 Tile-and-Halo ILT" width="100%" />

### MRC-Clean vs. Unregularized Mask (`−99.6%` Sub-MRC Specks)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/phase3_1_mrc_comparison.png" alt="MRC-Clean vs Unregularized ILT Comparison" width="100%" />

### Earlier Prototype Visuals (v1–v2)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/closed_loop_summary.png" alt="Closed-Loop Summary" width="100%" />
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_optimization_report.png" alt="ILT Optimization Report" width="100%" />
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_pareto_ablation.png" alt="ILT Pareto Ablation" width="100%" />

---

## Verified Benchmark Results (NVIDIA T4 GPU, `sm_75`)

### 1. Custom Fused Triton Kernels
| Kernel | Baseline | Fused Triton | Bandwidth | Speedup | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hopkins TCC `K=8` + Resist Fwd (`B=16, 384×384`)** | `3.655 ms` | **`0.647 ms`** | **`248.0 GB/s`** | **`5.65×`** | `8.34e-07` |
| **Hopkins TCC `K=8` + Resist Fwd+Bwd (Autograd)** | `8.821 ms` | **`2.357 ms`** | — | **`3.74×`** | `1.51e-12` *(grad)* |
| Resist Sigmoid + L2 Loss (`B=64, 512×512`) | `3.089 ms` | **`0.844 ms`** | `238.6 GB/s` | **`3.66×`** | `3.58e-07` |
| Dual-Pupil Complex FFT Multiply (`B=64, 512×512`) | `3.329 ms` | **`2.342 ms`** | `229.3 GB/s` | **`1.42×`** | **`0.00e+00`** |
| Packed `FP4 E2M1` Dequant (`v4.3`, `4096×4096`) | `0.279 ms` *(FP16)* | **`0.238 ms`** | `180.6 GB/s` | **`1.17×` vs FP16** | `3.05e-05` |
| Fused `FP4 E2M1` GEMV (`v5.4`, `1×4096×4096`) | `0.163 ms` *(FP16)* / `0.352 ms` *(FP32)* | **`0.056 ms`** *(0.054 kern)* | `174.8 GB/s` | **`2.92×` FP16 / `6.31×` FP32** | `7.54e-02` *(v5.5 `u32`: `3.43e-05`)* |

### 2. Real Foundry Hotspot Detection (`OpenHSDBench`, `FP16` Inference)
| Dataset / Protocol | Train Split | Test Split | Acc | Recall | Prec | F1 | FAR (FA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ICCAD-2012** (`thr=0.5`) | `712 HS / 16,151 NHS` | `2,524 HS / 13,179 NHS` | **`98.93%`** | `94.26%` | `99.04%` | `96.59%` | **`0.17%`** (`23`) |
| **ICCAD-2012** (`thr=0.3`) | `712 HS / 16,151 NHS` | `2,524 HS / 13,179 NHS` | — | **`96.39%`** | — | **`97.53%`** | `0.24%` (`32`) |
| **Via-1** (In-Domain) | `3,429 HS / 10,279 NHS` | `2,267 HS / 6,877 NHS` | `85.94%` | `89.15%` | `66.02%` | `75.86%` | `15.12%` (`1,040`) |
| **Via-1 → Via-2** (Zero-Shot Unseen) | `via-1 train` | `723 HS / 7,465 NHS` | `91.44%` | `72.61%` | `51.07%` | `59.97%` | `6.74%` (`503`) |

> On ICCAD-2012 (15,703 test clips), `FP16` matched `FP32` identically while running **`1.59×` faster** (`3.36s → 2.11s`, ~7,442 clips/sec). The `−16.5 pp` Recall drop on unseen `via-2` highlights real cross-design domain shift.

### 3. Hopkins TCC Partial-Coherence ILT (Real ICCAD-2012 Clip `#0`, 3 Process Corners)
- **Single-pupil closed-loop fix:** Nominal L2 `5,352 → 1,698 px` (**`−68.3%`**), Defocus L2 `7,335 → 3,698 px` (**`−49.6%`**)
- **Hopkins TCC (`K=8`, annular, 250 steps in `1.48s`):**
  - **PVBand (3-corner):** `1,718 → 357 px` (**`−79.2%`**)
  - **Inner Corner L2:** `2,258 → 626 px` (**`−72.3%`**) | Nominal L2: `774 → 795 px`

### 4. Full-Layout `1024×1024` Tile-and-Halo Engine + MRC-Clean GDSII
- **FP16 CNN Triage:** Flagged **`4/4` true hotspots (`0` false alarms)**, skipping 12 clean tiles (**`4.0×` ILT compute saved**).
- **Binary GDSII Export:** `full_layout_tcc_ilt_mrc.gds` (`339,170 bytes`, ready for **KLayout** — Layer `1/0` target, Layer `2/0` MRC-clean ILT mask).

| Metric | Target (Naive) | Unregularized ILT | **MRC-Clean ILT** |
| :--- | :---: | :---: | :---: |
| Hotspot PVBand (px) | `7,655` | `1,360` (`−82.2%`) | **`3,605` (`−52.9%`)** |
| GDSII Polygons | `1,445` | `4,164` | **`1,498`** |
| Sub-MRC Specks (`<12 px`) | — | `5,944` | **`23` (`−99.6%`)** |
| GDSII File Size (bytes) | — | `555,782` | **`339,170` (`−39.0%`)** |

### 5. Edge Quantization (`ONNX Runtime` CPU, `batch=32, 128×128`)
| Format | Model Size | Latency | Acc | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ONNX FP32 | `941.3 KB` | `28.72 ms/batch` | `90.83%` | `89.26%` | `90.76%` |
| **ONNX INT8 (Static PTQ)** | **`244.5 KB`** (`3.85×` smaller) | **`25.91 ms/batch`** (`1.11×` faster) | **`91.25%`** | **`94.21%`** | **`91.57%`** |

---

## Citation & Datasets
- Real layout benchmarks from [OpenHSDBench (TCAD 2026)](https://github.com/yxgnahz/OpenHSDBench) (`MIT` license).

## License
MIT License — Asad Ali (`Asadkhan282`)
