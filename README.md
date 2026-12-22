# GPU-Accelerated Computational Lithography: Hotspot Detection, Fused Triton ILT & GDSII Export

An end-to-end prototype bridging **physical design / semiconductor manufacturing** and **GPU systems engineering**:
1. **Physics-labeled lithography hotspot dataset** (1,200 `128×128` clips labeled via optical defocus + dose-variation FFT simulation)
2. **Quantized Hotspot Detector CNN** (`FP32`, `FP16`, `BF16`, **ONNX INT8 PTQ**, and block-scaled simulated `FP4 E2M1`)
3. **Two custom fused Triton kernels** (resist sigmoid + L2 loss, and bit-exact dual-pupil complex FFT multiply)
4. **Differentiable FFT Optical ILT Optimizer** (CPU NumPy baseline + PyTorch CUDA) with **EPE / PVBand / MRC Pareto ablation**
5. **Closed-loop verification & binary GDSII mask export** (`gdstk` + built-in pure-Python writer for **KLayout** inspection)

---

## Visual Results

### Closed-Loop Hotspot Fix (`FP16 CNN → GPU ILT → Defocus Re-Verify`)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/closed_loop_summary.png" alt="Closed-Loop Summary" width="100%" />

### 5-Panel ILT Optimization Report (`256×256` Metal Clip)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_optimization_report.png" alt="ILT Optimization Report" width="100%" />

### ILT Pareto Ablation: Wafer Fidelity vs. Mask Manufacturability
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/ilt_pareto_ablation.png" alt="ILT Pareto Ablation" width="100%" />

### ONNX Runtime Edge Deployment: FP32 vs. Static INT8 (PTQ)
<img src="https://raw.githubusercontent.com/Asadkhan282/gpu-litho-ilt-triton/main/onnx_quantization_comparison.png" alt="ONNX INT8 Quantization Comparison" width="100%" />

---

## Verified Benchmark Results (NVIDIA T4 GPU, `sm_75`)

### 1. Custom Fused Triton Kernels vs. Eager PyTorch (`batch=64, 512×512 FP32`)
| Kernel | Eager PyTorch | Fused Triton | Bandwidth (Eager → Triton) | Speedup | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Resist Sigmoid + L2 Loss | `3.089 ms` | **`0.844 ms`** | `65.2 → 238.6 GB/s` | **`3.66×`** | `3.58e-07` |
| Dual-Pupil Complex Multiply | `3.329 ms` | **`2.342 ms`** | `161.3 → 229.3 GB/s` | **`1.42×`** | **`0.00e+00`** |

> Both custom Triton kernels consistently saturate the T4's practical GDDR6 bandwidth ceiling (**~229–239 GB/s**).

### 2. Differentiable Optical ILT Optimizer (`256×256` Metal Clip, 160 Adam Steps)
| Backend | Runtime | ms/iter | Speedup vs. Local CPU | L2 Error (Naive → ILT) | PVBand (Naive → ILT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Local CPU (Intel i5, NumPy) | `9.18 s` | `57.38 ms` | `1.00×` | `494 → 156 px` (`−68.4%`) | `2,640 → 1,912 px` (`−27.6%`) |
| Cloud CPU (NumPy) | `2.36 s` | `14.75 ms` | `3.89×` | `494 → 156 px` (`−68.4%`) | `2,640 → 1,912 px` (`−27.6%`) |
| **GPU (PyTorch CUDA, T4)** | **`0.598 s`** | **`3.74 ms`** | **`15.4×`** | **`494 → 155 px` (`−68.6%`)** | — |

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

### 5. ILT Quality vs. Mask Complexity Ablation (`2,760` Target Edge Points, `10 nm/px`)
| Config | L2 (px) | PVB (nm²) | EPE avg | EPE max | Viol >10 nm | Polys | Verts | Specks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive | `494` | `264,000` | `2.77 nm` | `35.97 nm` | `260` | `6` | `27` | `0` |
| `tv=0.0` | `157` | **`178,400`** | `0.75 nm` | `21.97 nm` | `76` | `32` | `1,181` | `17` |
| **`tv=0.002`** | **`155`** | `191,200` | **`0.74 nm`** | **`21.97 nm`** | `76` | `19` | `1,077` | `5` |
| **`tv=0.01`** | `193` | `198,300` | `0.84 nm` | `21.97 nm` | **`68`** | `17` | `1,118` | `2` |
| `tv=0.05` | `413` | `184,800` | `1.64 nm` | `28.00 nm` | `91` | `17` | `1,208` | **`0`** |

### 6. v3 Edge Deployment: ONNX Runtime FP32 vs. Static INT8 (PTQ, CPU `batch=32, 128×128`)
| Model | Size (KB) | ms/batch | Acc | Recall | F1 | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ONNX FP32 | `941.3` | `28.72` | `90.83%` | `89.26%` | `90.76%` | `7.56%` |
| **ONNX INT8 (PTQ)** | **`244.5`** | **`25.91`** | **`91.25%`** | **`94.21%`** | **`91.57%`** | `11.76%` |

> **Compression:** **`3.85×` smaller** (`941.3 KB → 244.5 KB`) | **CPU latency speedup:** **`1.11×`** | **Recall gain:** **`+4.95%`**

---

## Repository Files
- `litho_ilt_mvp.py` — Pure NumPy/OpenCV CPU prototype with built-in binary GDSII writer (no PyTorch or `gdstk` required).
- `litho_ilt_gpu_colab.py` — CUDA/PyTorch/Triton/FP4 benchmark & `gdstk` exporter for Google Colab (T4 GPU).
- `litho_ilt_v2_triton_epe.py` — v2 dual-pupil fused Triton kernel, EPE/PVBand/MRC evaluator, and TV-smoothness Pareto ablation script.
- `litho_ilt_v3_onnx_int8.py` — v3 ONNX export (`dynamo=False`, `opset 17`) and calibrated static INT8 PTQ deployment benchmark.
- `ilt_optimized_mask.gds` — Verified binary GDSII mask overlay ready to open in **KLayout**.

## How to Run
**Local CPU MVP (Windows/Linux):**
    pip install numpy matplotlib opencv-python
    python litho_ilt_mvp.py

**Google Colab (T4 GPU) — v1, v2 & v3:**
    pip install -q triton gdstk opencv-python-headless onnx onnxruntime onnxscript
    python litho_ilt_gpu_colab.py
    python litho_ilt_v2_triton_epe.py
    python litho_ilt_v3_onnx_int8.py

## Roadmap
- [x] Fuse complex frequency-space dual-pupil optical multiplication into Triton (`1.42×`, bit-exact `0.00e+00`).
- [x] Add Edge Placement Error (EPE), PVBand (`nm²`), and MRC complexity Pareto ablation.
- [x] Add ONNX Runtime static INT8 (PTQ) export & edge-deployment benchmark (`3.85×` smaller, `1.11×` faster).
- [ ] Swap in real **ICCAD 2012** (`OpenHSDBench`) and **ICCAD-13 / LithoBench** layout clips.
- [ ] Add **packed 4-bit (FP4/INT4) Triton dequant-in-register kernels** and TensorRT comparison.
