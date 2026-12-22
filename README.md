# GPU-Accelerated Computational Lithography: Hotspot Detection, Fused Triton ILT & GDSII Export

An end-to-end prototype bridging **physical design / semiconductor manufacturing** and **GPU systems engineering**:
1. **Physics-labeled lithography hotspot dataset** (1,200 `128×128` clips labeled via optical defocus + dose-variation FFT simulation)
2. **Quantized Hotspot Detector CNN** (`FP32`, `FP16`, `BF16`, and block-scaled simulated `FP4 E2M1`)
3. **Custom fused Triton kernel** (resist sigmoid threshold + L2 loss)
4. **Differentiable FFT Optical ILT Optimizer** (CPU NumPy baseline + PyTorch CUDA)
5. **Closed-loop verification & binary GDSII mask export** (`gdstk` + built-in pure-Python writer for **KLayout** inspection)

---

## Visual Results

### Closed-Loop Hotspot Fix (`FP16 CNN → GPU ILT → Defocus Re-Verify`)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/closed_loop_summary.png" alt="Closed-Loop Summary" width="100%" />

### 5-Panel ILT Optimization Report (`256×256` Metal Clip)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_optimization_report.png" alt="ILT Optimization Report" width="100%" />

---

## Verified Benchmark Results (NVIDIA T4 GPU, `sm_75`)

### 1. Custom Fused Triton Kernel vs. Eager PyTorch (`batch=64, 512×512 FP32`)
| Implementation | Latency | Effective Bandwidth | Speedup | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: |
| Eager PyTorch | `3.089 ms` | `65.2 GB/s` | `1.00×` | — |
| **Fused Triton** | **`0.844 ms`** | **`238.6 GB/s`** | **`3.66×`** | `3.58e-07` |

### 2. Differentiable Optical ILT Optimizer (`256×256` Metal Clip, 160 Adam Steps)
| Backend | Runtime | ms/iter | L2 Error (Naive → ILT) | PVBand (Naive → ILT) |
| :--- | :---: | :---: | :---: | :---: |
| CPU (NumPy) | `2.36 s` | `14.75 ms` | `494 → 156 px` (`−68.4%`) | `2,640 → 1,912 px` (`−27.6%`) |
| **GPU (PyTorch CUDA, T4)** | **`0.598 s`** | **`3.74 ms`** | **`494 → 155 px` (`−68.6%`)** | — |

### 3. Hotspot CNN Performance (`batch=32, 256×256`) & Accuracy (1,200 Clips, 25 Epochs)
| Precision | ms/batch | tiles/sec | Peak VRAM | Accuracy | Precision | Recall | F1 | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | `6.007` | `5,327.3` | `152.10 MB` | `90.00%` | `90.76%` | `89.26%` | `90.00%` | `9.24%` |
| **FP16** | **`3.480`** | **`9,194.9`** | **`122.30 MB`** | **`90.00%`** | **`90.76%`** | **`89.26%`** | **`90.00%`** | **`9.24%`** |
| BF16 *(T4 Turing)* | `9.950` | `3,216.1` | `88.71 MB` | — | — | — | — | — |
| FP4 E2M1 *(sim)* | `5.935` | `5,392.0` | `152.59 MB` | `87.08%` | `80.41%` | `98.35%` | `88.48%` | `24.37%` |

> **Hardware notes:**
> - **FP16** delivers a **`1.73×` speedup** and **`−19.6%` VRAM** with **zero accuracy loss** on T4 Tensor Cores.
> - **BF16** regresses in latency on Turing (`sm_75`) because native BF16 Tensor Cores arrived with Ampere (`sm_80`).
> - **`FP4_E2M1_sim`** uses fake-quantized FP32 storage to measure algorithmic/yield degradation (`−2.92%` acc, `−1.52%` F1, `98.35%` recall); real 4-bit speedups require packed storage with custom dequant kernels or native FP4 hardware.

### 4. Closed-Loop Hotspot Fix (`Test Clip #0`)
- **FP16 Detector Output:** Flagged as `HOTSPOT` (True Label = `1`)
- **Defocused L2 Error:** **`892 px → 160 px` (`82.1%` reduction)** — well below the `652 px` failure threshold
- **GDSII Export:** `ilt_optimized_mask.gds` (Layers **`1/0`** target, **`2/0`** ILT mask, **`3/0`** printed wafer)

---

---

## v2 Upgrade: Dual-Pupil Triton Kernel & EPE / MRC Pareto Ablation

### Fused Triton Dual-Pupil Complex Multiply (`batch=64, 512×512 FP32`)
| Implementation | Latency | Effective Bandwidth | Speedup | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: |
| Eager PyTorch | `3.329 ms` | `161.3 GB/s` | `1.00×` | — |
| **Fused Triton** | **`2.342 ms`** | **`229.3 GB/s`** | **`1.42×`** | **`0.00e+00`** |

### ILT Quality vs. Mask Complexity (`2,760` Target Edge Points, `10 nm/px`)
| Config | L2 (px) | PVB (nm²) | EPE avg | EPE max | Viol >10 nm | Polys | Verts | Specks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive | `494` | `264,000` | `2.77 nm` | `35.97 nm` | `260` | `6` | `27` | `0` |
| `tv=0.0` | `157` | **`178,400`** | `0.75 nm` | `21.97 nm` | `76` | `32` | `1,181` | `17` |
| **`tv=0.002`** | **`155`** | `191,200` | **`0.74 nm`** | **`21.97 nm`** | `76` | `19` | `1,077` | `5` |
| **`tv=0.01`** | `193` | `198,300` | `0.84 nm` | `21.97 nm` | **`68`** | `17` | `1,118` | `2` |
| `tv=0.05` | `413` | `184,800` | `1.64 nm` | `28.00 nm` | `91` | `17` | `1,208` | **`0`** |

<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_pareto_ablation.png" alt="ILT Pareto Ablation" width="100%" />

## Repository Files
- `litho_ilt_mvp.py` — Pure NumPy/OpenCV CPU prototype with built-in binary GDSII writer (no PyTorch or `gdstk` required).
- `litho_ilt_gpu_colab.py` — CUDA/PyTorch/Triton/FP4 benchmark & `gdstk` exporter designed for Google Colab (T4 GPU).
- `ilt_optimized_mask.gds` — Verified binary GDSII mask overlay ready to open in **KLayout**.

## How to Run
**Local CPU MVP (Windows/Linux):**
    pip install numpy matplotlib opencv-python
    python litho_ilt_mvp.py

**Google Colab (T4 GPU):**
    pip install -q triton gdstk opencv-python-headless
    python litho_ilt_gpu_colab.py

## Roadmap
- Swap in real **ICCAD 2012** (`OpenHSDBench`) and **ICCAD-13 / LithoBench** layout clips.
- Add **INT8 TensorRT / ONNX Runtime** inference benchmarks alongside FP16 and packed 4-bit kernels.
- Fuse the complex frequency-space optical multiplication into the Triton kernel.
