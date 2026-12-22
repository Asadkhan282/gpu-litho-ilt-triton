"""
gpu-litho-ilt-triton v3: Production ONNX Export & INT8 Quantization Benchmark
-----------------------------------------------------------------------------
Trains LithoHotspotCNN on 1,200 physics-labeled lithography clips (defocus/dose),
exports to ONNX, applies INT8 quantization via ONNX Runtime, and compares:
  - PyTorch FP32 / FP16 / FP4 (E2M1 sim)
  - ONNX Runtime FP32 / INT8 (real compressed disk size, latency, throughput, Acc/F1/FAR)

Generates:
  - hotspot_cnn_fp32.onnx
  - hotspot_cnn_int8.onnx
  - onnx_quantization_comparison.png

Run in Google Colab (T4 GPU):
    !pip install -q onnx onnxruntime numpy matplotlib
    !python litho_ilt_v3_onnx_int8.py
"""

import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, quantize_static, CalibrationDataReader, QuantType


# ---------------------------------------------------------------------------
# 1. Physics-Labeled Lithography Hotspot Dataset
# ---------------------------------------------------------------------------
def generate_litho_dataset(n_samples=1200, size=128, seed=7, device="cuda"):
    rng = np.random.default_rng(seed)
    freq = torch.fft.fftfreq(size, device=device)
    FY, FX = torch.meshgrid(freq, freq, indexing="ij")
    cutoff_r = 1.0 / (2.0 * np.pi * 4.2)
    r2 = FX**2 + FY**2
    k_nom = torch.exp(-0.5 * r2 / (cutoff_r**2))
    k_nom = k_nom / k_nom[0, 0]
    k_def = k_nom * torch.exp(-0.35 * r2 / (cutoff_r**2))

    X_list, err_list = [], []
    with torch.no_grad():
        for i in range(n_samples):
            clip = np.zeros((size, size), dtype=np.float32)
            is_tight = (i % 2 == 0)
            n_lines = rng.integers(2, 5)
            y_pos = rng.integers(14, 28)
            for _ in range(n_lines):
                h = int(rng.integers(12, 20))
                w = int(rng.integers(44, 88))
                x0 = int(rng.integers(10, max(11, size - w - 10)))
                if y_pos + h >= size - 8:
                    break
                clip[y_pos:y_pos + h, x0:x0 + w] = 1.0
                gap = int(rng.integers(6, 12)) if is_tight else int(rng.integers(18, 30))
                y_pos += h + gap
            if is_tight and rng.random() < 0.7:
                vx = int(rng.integers(24, size - 36))
                vy = int(rng.integers(20, size - 48))
                clip[vy:vy + 26, vx:vx + 10] = 1.0

            t = torch.from_numpy(clip).to(device)
            f_def = torch.fft.ifft2(torch.fft.fft2(t) * k_def).real
            w_def = (f_def * f_def > 0.30).float()
            l2_def = ((w_def - t) ** 2).sum().item()
            X_list.append(clip)
            err_list.append(l2_def)

    errs = np.array(err_list)
    thresh = np.median(errs)
    y_np = (errs >= thresh).astype(np.int64)
    X_np = np.stack(X_list)[:, None, :, :]
    print(f"Dataset: {n_samples} clips ({size}x{size}) | Hotspots: {y_np.sum()} | Non-hotspots: {(1-y_np).sum()} | Thresh: {thresh:.0f} px")
    return X_np, y_np


# ---------------------------------------------------------------------------
# 2. Model & Quantization Helpers
# ---------------------------------------------------------------------------
class LithoHotspotCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.net(x)


class LithoCalibReader(CalibrationDataReader):
    def __init__(self, X_calib: np.ndarray, input_name: str = "input", batch_size: int = 16):
        self.data = [
            {input_name: X_calib[i:i + batch_size].astype(np.float32)}
            for i in range(0, len(X_calib), batch_size)
        ]
        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)


def metrics_from_preds(preds: np.ndarray, gt: np.ndarray):
    tp = int(((preds == 1) & (gt == 1)).sum())
    tn = int(((preds == 0) & (gt == 0)).sum())
    fp = int(((preds == 1) & (gt == 0)).sum())
    fn = int(((preds == 0) & (gt == 1)).sum())
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    far = fp / max(1, fp + tn)
    return acc, prec, rec, f1, far


def eval_onnx_session(sess: ort.InferenceSession, X_test: np.ndarray, y_test: np.ndarray, batch_size: int = 32, iters: int = 20):
    input_name = sess.get_inputs()[0].name
    preds_all = []
    for i in range(0, len(X_test), batch_size):
        out = sess.run(None, {input_name: X_test[i:i + batch_size].astype(np.float32)})[0]
        preds_all.append(out.argmax(axis=1))
    preds = np.concatenate(preds_all)
    acc, prec, rec, f1, far = metrics_from_preds(preds, y_test)

    # Latency benchmark on fixed batch
    bx = X_test[:batch_size].astype(np.float32)
    for _ in range(5):
        sess.run(None, {input_name: bx})
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, {input_name: bx})
    ms_batch = (time.perf_counter() - t0) * 1000.0 / iters
    return acc, prec, rec, f1, far, ms_batch


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_np, y_np = generate_litho_dataset(n_samples=1200, size=128, seed=7, device=device)
    split = int(0.8 * len(X_np))
    X_train, y_train = X_np[:split], y_np[:split]
    X_test, y_test = X_np[split:], y_np[split:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=32, shuffle=True,
    )

    model = LithoHotspotCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for _ in range(25):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            crit(model(bx), by).backward()
            opt.step()
        sched.step()
    print(f"Training completed in {time.perf_counter() - t0:.2f} s\n")

    # Export to ONNX FP32 (opset 17) on CPU for clean portability
    model_cpu = copy.deepcopy(model).cpu().eval()
    fp32_path = "hotspot_cnn_fp32.onnx"
    int8_path = "hotspot_cnn_int8_static.onnx"
    dummy = torch.randn(1, 1, 128, 128)
    torch.onnx.export(
        model_cpu, dummy, fp32_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    # Static INT8 Post-Training Quantization (PTQ) calibrated on real training clips
    calib_reader = LithoCalibReader(X_train[:160], input_name="input", batch_size=16)
    quantize_static(
        model_input=fp32_path,
        model_output=int8_path,
        calibration_data_reader=calib_reader,
        quant_format=ort.quantization.QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )

    fp32_kb = os.path.getsize(fp32_path) / 1024.0
    int8_kb = os.path.getsize(int8_path) / 1024.0

    # Evaluate ONNX Runtime CPU sessions (measures real INT8 compression & CPU edge speedup)
    sess_fp32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

    r_fp32 = eval_onnx_session(sess_fp32, X_test, y_test, batch_size=32)
    r_int8 = eval_onnx_session(sess_int8, X_test, y_test, batch_size=32)

    print("=== ONNX Runtime Edge Deployment Benchmark (CPU, batch=32, 128x128) ===")
    print(f"{'Model':<18} {'Size(KB)':>9} {'ms/batch':>9} {'Acc':>7} {'Recall':>7} {'F1':>7} {'FAR':>7}")
    print(f"{'ONNX FP32':<18} {fp32_kb:>9.1f} {r_fp32[5]:>9.2f} {r_fp32[0]*100:>6.2f}% {r_fp32[2]*100:>6.2f}% {r_fp32[3]*100:>6.2f}% {r_fp32[4]*100:>6.2f}%")
    print(f"{'ONNX INT8 (PTQ)':<18} {int8_kb:>9.1f} {r_int8[5]:>9.2f} {r_int8[0]*100:>6.2f}% {r_int8[2]*100:>6.2f}% {r_int8[3]*100:>6.2f}% {r_int8[4]*100:>6.2f}%")
    print(f"\nCompression: {fp32_kb/max(int8_kb,1):.2f}x smaller | Latency speedup: {r_fp32[5]/max(r_int8[5],1e-4):.2f}x")

    # Summary chart
    labels = ["ONNX FP32", "ONNX INT8 (PTQ)"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=150, facecolor="#0f172a")
    panels = [
        (axes[0], [fp32_kb, int8_kb], "Model Size (KB)", ["#38bdf8", "#22c55e"]),
        (axes[1], [r_fp32[5], r_int8[5]], "Latency (ms/batch=32)", ["#38bdf8", "#f59e0b"]),
        (axes[2], [r_fp32[3] * 100, r_int8[3] * 100], "F1 Score (%)", ["#38bdf8", "#a855f7"]),
    ]
    for ax, vals, title, colors in panels:
        ax.set_facecolor("#1e293b")
        bars = ax.bar(labels, vals, color=colors, width=0.52)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")
        ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(axis="y", alpha=0.18, color="#94a3b8")
        for s in ax.spines.values():
            s.set_edgecolor("#334155")
    fig.suptitle("LithoHotspotCNN: ONNX FP32 vs. Static INT8 (PTQ)", color="#f8fafc", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("onnx_quantization_comparison.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("Saved: onnx_quantization_comparison.png")


if __name__ == "__main__":
    main()