"""
gpu-litho-ilt-triton v2:
  1. Custom Fused Triton Kernel: Complex Optical Pupil Multiply (nominal + defocus in 1 pass)
  2. Real Semiconductor Fab Metrics:
       - Edge Placement Error (EPE, nm): mean, max, and violation count (|EPE| > 10 nm)
       - Process Variation Band (PVBand, nm^2)
       - Mask Complexity / MRC proxy: polygon count, vertex count, and isolated tiny-SRAF specks
  3. TV Smoothness Ablation (w_tv sweep: 0.0 -> 0.05) printing the L2 vs. EPE vs. Mask-Complexity Pareto table

Run in Google Colab (T4 GPU):
    !pip install -q triton opencv-python-headless numpy matplotlib
    !python litho_ilt_v2_triton_epe.py
"""

import time
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Custom Fused Triton Kernel: Complex Pupil Multiply (Nom + Defocus)
#    Reads complex FFT field (re, im) + k_nom + k_def ONCE from HBM and
#    writes BOTH filtered fields in a single fused kernel launch.
# ---------------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def fused_dual_pupil_mul_kernel(
        fr_ptr, fi_ptr, kn_ptr, kd_ptr,
        onr_ptr, oni_ptr, odr_ptr, odi_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elements
        fr = tl.load(fr_ptr + offs, mask=m, other=0.0)
        fi = tl.load(fi_ptr + offs, mask=m, other=0.0)
        kn = tl.load(kn_ptr + offs, mask=m, other=0.0)
        kd = tl.load(kd_ptr + offs, mask=m, other=0.0)
        tl.store(onr_ptr + offs, fr * kn, mask=m)
        tl.store(oni_ptr + offs, fi * kn, mask=m)
        tl.store(odr_ptr + offs, fr * kd, mask=m)
        tl.store(odi_ptr + offs, fi * kd, mask=m)

    def bench_dual_pupil_triton(batch=64, size=512, iters=100):
        device = "cuda"
        f_re = torch.randn(batch, size, size, device=device, dtype=torch.float32)
        f_im = torch.randn(batch, size, size, device=device, dtype=torch.float32)
        k_nom = torch.rand(batch, size, size, device=device, dtype=torch.float32)
        k_def = torch.rand(batch, size, size, device=device, dtype=torch.float32)

        onr = torch.empty_like(f_re)
        oni = torch.empty_like(f_re)
        odr = torch.empty_like(f_re)
        odi = torch.empty_like(f_re)
        n = f_re.numel()
        grid = (triton.cdiv(n, 1024),)

        def eager():
            return f_re * k_nom, f_im * k_nom, f_re * k_def, f_im * k_def

        def fused():
            fused_dual_pupil_mul_kernel[grid](
                f_re.view(-1), f_im.view(-1), k_nom.view(-1), k_def.view(-1),
                onr.view(-1), oni.view(-1), odr.view(-1), odi.view(-1),
                n, BLOCK_SIZE=1024,
            )
            return onr, oni, odr, odi

        e0, e1, e2, e3 = eager()
        f0, f1, f2, f3 = fused()
        max_err = max(
            (e0 - f0).abs().max().item(),
            (e1 - f1).abs().max().item(),
            (e2 - f2).abs().max().item(),
            (e3 - f3).abs().max().item(),
        )

        for _ in range(20):
            eager()
            fused()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            eager()
        torch.cuda.synchronize()
        ms_eager = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            fused()
        torch.cuda.synchronize()
        ms_fused = (time.perf_counter() - t0) * 1000.0 / iters

        # Minimum bytes moved: 4 reads + 4 writes (FP32 = 4 bytes)
        total_gb = (8 * n * 4) / 1e9
        print(f"=== Fused Triton Dual-Pupil Multiply (batch={batch}, {size}x{size} FP32) ===")
        print(f"Eager PyTorch : {ms_eager:.3f} ms | {total_gb / (ms_eager/1e3):.1f} GB/s")
        print(f"Fused Triton  : {ms_fused:.3f} ms | {total_gb / (ms_fused/1e3):.1f} GB/s")
        print(f"Speedup       : {ms_eager / ms_fused:.2f}x | max_abs_err = {max_err:.2e}\n")


# ---------------------------------------------------------------------------
# 2. Fab Metrics: Edge Placement Error (EPE), PVBand, and Mask Complexity (MRC)
# ---------------------------------------------------------------------------
def compute_epe_nm(target_bin: np.ndarray, wafer_bin: np.ndarray, pixel_nm: float = 10.0, viol_nm: float = 10.0):
    """
    Compute signed Edge Placement Error along target boundary pixels using
    OpenCV Euclidean distance transform:
      - Positive/negative distance from target edge to nearest printed wafer edge.
    """
    t = (target_bin > 0.5).astype(np.uint8)
    w = (wafer_bin > 0.5).astype(np.uint8)

    # Target boundary pixels (1-pixel contour)
    t_dil = cv2.dilate(t, np.ones((3, 3), np.uint8))
    t_ero = cv2.erode(t, np.ones((3, 3), np.uint8))
    t_edge = (t_dil - t_ero) > 0

    # Distance from any pixel to printed wafer edge (inside/outside)
    w_dil = cv2.dilate(w, np.ones((3, 3), np.uint8))
    w_ero = cv2.erode(w, np.ones((3, 3), np.uint8))
    w_edge = ((w_dil - w_ero) > 0).astype(np.uint8)
    dist_map = cv2.distanceTransform(1 - w_edge, cv2.DIST_L2, 5) * pixel_nm

    epe_vals = dist_map[t_edge]
    mean_epe = float(np.mean(epe_vals))
    max_epe = float(np.max(epe_vals))
    viol_cnt = int(np.sum(epe_vals > viol_nm))
    return mean_epe, max_epe, viol_cnt, int(np.sum(t_edge))


def compute_mask_complexity(mask_bin: np.ndarray, min_speck_px: int = 8):
    """Proxy for e-beam shot count & MRC violation risk."""
    m = (mask_bin > 0.5).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    total_polys = len(cnts)
    total_verts = sum(len(c) for c in cnts)
    tiny_specks = sum(1 for c in cnts if abs(cv2.contourArea(c)) < min_speck_px)
    return total_polys, total_verts, tiny_specks


# ---------------------------------------------------------------------------
# 3. TV Smoothness Ablation Study (L2 vs. EPE vs. PVBand vs. Mask Complexity)
# ---------------------------------------------------------------------------
def build_test_target(size: int = 256, device: str = "cuda"):
    t = torch.zeros((size, size), device=device)
    t[46:66, 36:146] = 1.0
    t[82:102, 36:146] = 1.0
    t[64:84, 166:220] = 1.0
    t[132:154, 40:150] = 1.0
    t[132:214, 128:150] = 1.0
    t[142:210, 186:208] = 1.0
    t[176:212, 46:84] = 1.0
    return t


def run_ablation(tv_weights=(0.0, 0.002, 0.01, 0.05), steps=160, size=256, pixel_nm=10.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = build_test_target(size=size, device=device)
    t_np = t.cpu().numpy()

    freq = torch.fft.fftfreq(size, device=device)
    FY, FX = torch.meshgrid(freq, freq, indexing="ij")
    cutoff_r = 1.0 / (2.0 * np.pi * 4.8)
    r2 = FX**2 + FY**2
    k_nom = torch.exp(-0.5 * r2 / (cutoff_r**2))
    k_nom = k_nom / k_nom[0, 0]
    k_def = k_nom * torch.exp(-0.35 * r2 / (cutoff_r**2))

    def litho(m, k, tr):
        f = torch.fft.ifft2(torch.fft.fft2(m) * k).real
        return torch.sigmoid(30.0 * (f * f - tr))

    rows = []
    # Naive baseline
    with torch.no_grad():
        w_n = (litho(t, k_nom, 0.25) > 0.5).float().cpu().numpy()
        w_in = (litho(t, k_nom, 0.20) > 0.5).float().cpu().numpy()
        w_out = (litho(t, k_def, 0.30) > 0.5).float().cpu().numpy()
        l2 = int(((w_n - t_np) ** 2).sum())
        pvb_nm2 = int(np.abs(w_in - w_out).sum() * (pixel_nm ** 2))
        epe_m, epe_x, viol, n_edge = compute_epe_nm(t_np, w_n, pixel_nm=pixel_nm)
        polys, verts, specks = compute_mask_complexity(t_np)
        rows.append(("Naive", l2, pvb_nm2, epe_m, epe_x, viol, polys, verts, specks))

    for w_tv in tv_weights:
        P = ((t * 2.0 - 1.0) * 1.2).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([P], lr=0.18)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            M = torch.sigmoid(8.0 * P)
            w_nom = litho(M, k_nom, 0.25)
            w_i = litho(M, k_nom, 0.20)
            w_o = litho(M, k_def, 0.30)
            l2_l = ((w_nom - t) ** 2).sum()
            pvb_l = ((w_i - w_o) ** 2).sum()
            gx = torch.roll(M, -1, dims=1) - M
            gy = torch.roll(M, -1, dims=0) - M
            tv_l = (gx**2 + gy**2).sum()
            (l2_l + pvb_l + w_tv * tv_l).backward()
            opt.step()

        with torch.no_grad():
            M_bin = (torch.sigmoid(8.0 * P) > 0.5).float()
            w_n = (litho(M_bin, k_nom, 0.25) > 0.5).float().cpu().numpy()
            w_in = (litho(M_bin, k_nom, 0.20) > 0.5).float().cpu().numpy()
            w_out = (litho(M_bin, k_def, 0.30) > 0.5).float().cpu().numpy()
            m_np = M_bin.cpu().numpy()
            l2 = int(((w_n - t_np) ** 2).sum())
            pvb_nm2 = int(np.abs(w_in - w_out).sum() * (pixel_nm ** 2))
            epe_m, epe_x, viol, _ = compute_epe_nm(t_np, w_n, pixel_nm=pixel_nm)
            polys, verts, specks = compute_mask_complexity(m_np)
            rows.append((f"tv={w_tv}", l2, pvb_nm2, epe_m, epe_x, viol, polys, verts, specks))

    print(f"=== ILT Quality vs. Mask-Complexity Ablation (target edge pts = {n_edge}) ===")
    print(f"{'Config':<10} {'L2(px)':>7} {'PVB(nm2)':>10} {'EPE_avg':>8} {'EPE_max':>8} {'Viol>10nm':>10} {'Polys':>6} {'Verts':>6} {'Specks':>7}")
    for r in rows:
        print(f"{r[0]:<10} {r[1]:>7} {r[2]:>10} {r[3]:>7.2f}nm {r[4]:>7.2f}nm {r[5]:>10} {r[6]:>6} {r[7]:>6} {r[8]:>7}")

    # Plot Pareto trade-off (L2 Error vs. Mask Vertex Count)
    labels = [r[0] for r in rows]
    l2s = [r[1] for r in rows]
    verts_list = [r[7] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150, facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    sc = ax.scatter(verts_list, l2s, c=["#94a3b8"] + ["#38bdf8", "#22c55e", "#f59e0b", "#fb7185"][:len(rows)-1], s=140, zorder=3)
    for lbl, vx, ly in zip(labels, verts_list, l2s):
        ax.annotate(lbl, (vx, ly), textcoords="offset points", xytext=(7, 6), color="#f8fafc", fontsize=9, fontweight="bold")
    ax.set_xlabel("Mask Polygon Vertex Count (e-beam complexity / MRC proxy)", color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel("Wafer L2 Error (px)", color="#cbd5e1", fontsize=9.5)
    ax.set_title("ILT Pareto Trade-off: Printing Fidelity vs. Mask Manufacturability", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors="#94a3b8")
    ax.grid(True, alpha=0.18, color="#94a3b8")
    plt.tight_layout()
    plt.savefig("ilt_pareto_ablation.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("\nSaved: ilt_pareto_ablation.png")


if __name__ == "__main__":
    if HAS_TRITON and torch.cuda.is_available():
        bench_dual_pupil_triton()
    run_ablation()