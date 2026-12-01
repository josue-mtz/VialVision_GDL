#!/usr/bin/env python
"""
Fase 3 — Exporta a ONNX y mide la latencia ANTES (PyTorch) y DESPUÉS (ONNX Runtime / fp16).

  python src/export_benchmark.py --names unet deeplabv3plus \
      --ckpt-root /content/drive/MyDrive/VialVision/checkpoints \
      --models-dir /content/drive/MyDrive/VialVision/models --tag colab

Por modelo escribe  eval/benchmark_<name>_<tag>.json  y  <models-dir>/<name>.onnx
Mide con batch=1 a la resolución de entrenamiento (warm-up + varias repeticiones, con sincronización en GPU).
IMPORTANTE: la latencia de CPU depende de la máquina. Estas cifras son de Colab; en la Fase 4 repite la medición
del .onnx en TU laptop con  python src/bench_onnx.py <modelo.onnx>  (solo necesita onnxruntime).
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict_samples import load_model  # noqa: E402


def stats(ts_ms):
    """Resume tiempos en milisegundos con media, percentiles y FPS equivalente."""
    a = np.array(ts_ms)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "fps": float(1000 / a.mean()), "n": len(a)}


def bench_torch(model, h, w, device, half, warmup, iters):
    """Mide el modelo PyTorch tras calentamiento, con sincronización si usa GPU."""
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, 3, h, w, device=device)
    if half:
        m, x = m.half(), x.half()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    ts = []
    with torch.inference_mode():
        for _ in range(warmup):
            m(x)
        sync()
        for _ in range(iters):
            t = time.perf_counter()
            m(x)
            sync()
            ts.append((time.perf_counter() - t) * 1000)
    return stats(ts)


def bench_ort(sess, x, warmup, iters):
    """Mide una sesión ONNX Runtime después del calentamiento."""
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x})
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    return stats(ts)


def export_onnx(model, dummy, path):
    """Exporta el modelo con nombres estables de entrada/salida y opset 17."""
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)   # torch >= 2.5: forzar exportador clásico
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kw)


def main():
    """Exporta cada checkpoint, compara salidas PyTorch/ONNX y guarda benchmarks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--tag", default="colab")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--cpu-iters", type=int, default=20)
    a = ap.parse_args()

    import onnxruntime as ort
    torch.set_num_threads(os.cpu_count() or 1)   # mismos núcleos que ONNX Runtime -> comparación justa
    out_dir, models_dir = Path(a.out_dir), Path(a.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    has_gpu = torch.cuda.is_available()
    hw = {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
          "torch_threads": torch.get_num_threads(), "gpu": torch.cuda.get_device_name(0) if has_gpu else None,
          "torch": torch.__version__, "onnxruntime": ort.__version__, "tag": a.tag}
    print("Hardware:", hw)

    for name in a.names:
        ckpt = Path(a.ckpt_root) / name / "best.pth"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model, h, w = load_model(ckpt, torch.device("cpu"))
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {name} ({ck['arch']} + {ck['encoder']}) {h}x{w} | {n_params/1e6:.2f} M params ===")
        lat = {}

        lat["pytorch_cpu_fp32"] = bench_torch(model, h, w, torch.device("cpu"), False, 3, a.cpu_iters)
        print("  PyTorch CPU fp32      :", f"{lat['pytorch_cpu_fp32']['mean_ms']:.1f} ms")
        if has_gpu:
            dev = torch.device("cuda")
            lat["pytorch_gpu_fp32"] = bench_torch(model, h, w, dev, False, a.warmup, a.iters)
            lat["pytorch_gpu_fp16"] = bench_torch(model, h, w, dev, True, a.warmup, a.iters)
            print("  PyTorch GPU fp32      :", f"{lat['pytorch_gpu_fp32']['mean_ms']:.1f} ms")
            print("  PyTorch GPU fp16      :", f"{lat['pytorch_gpu_fp16']['mean_ms']:.1f} ms")

        # ---- ONNX
        onnx_path = models_dir / f"{name}.onnx"
        dummy = torch.randn(1, 3, h, w)
        export_onnx(model.eval(), dummy, onnx_path)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        x = dummy.numpy()
        with torch.inference_mode():
            ref = model(dummy).numpy()
        got = sess.run(None, {"input": x})[0]
        check = {"max_abs_diff": float(np.abs(ref - got).max()),
                 "argmax_agreement": float((ref.argmax(1) == got.argmax(1)).mean())}
        print(f"  ONNX vs PyTorch       : diff máx {check['max_abs_diff']:.2e} | mismo argmax {100*check['argmax_agreement']:.2f} %")
        lat["onnxruntime_cpu_fp32"] = bench_ort(sess, x, 3, a.cpu_iters)
        print("  ONNX Runtime CPU      :", f"{lat['onnxruntime_cpu_fp32']['mean_ms']:.1f} ms",
              f"({lat['onnxruntime_cpu_fp32']['fps']:.1f} FPS)")
        if "CUDAExecutionProvider" in ort.get_available_providers():
            sg = ort.InferenceSession(str(onnx_path), so, providers=["CUDAExecutionProvider"])
            lat["onnxruntime_gpu_fp32"] = bench_ort(sg, x, a.warmup, a.iters)

        res = {"name": name, "arch": ck["arch"], "encoder": ck["encoder"], "input_hw": [h, w],
               "params_millions": n_params / 1e6, "size_mb_fp32": n_params * 4 / 1e6,
               "onnx_size_mb": onnx_path.stat().st_size / 1e6, "onnx_check": check,
               "latency": lat, "hardware": hw}
        (out_dir / f"benchmark_{name}_{a.tag}.json").write_text(json.dumps(res, indent=2))
        print(f"  ✅ {onnx_path.name} ({res['onnx_size_mb']:.1f} MB) + eval/benchmark_{name}_{a.tag}.json")


if __name__ == "__main__":
    main()
