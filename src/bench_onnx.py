#!/usr/bin/env python
"""Mide la latencia/FPS de un .onnx en ESTA máquina (solo necesita onnxruntime + numpy).
Úsalo en tu laptop para documentar el hardware de la Fase 4:
  python src/bench_onnx.py models/unet.onnx --iters 50
"""
import argparse
import json
import platform
import time

import numpy as np
import onnxruntime as ort


def main():
    """Mide inferencia ONNX en CPU y muestra latencia, percentiles y FPS."""
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", default=None, help="guardar resultado en este archivo")
    a = ap.parse_args()

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(a.warmup):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(a.iters):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    res = {"onnx": a.onnx, "input_shape": shape, "mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)),
           "p95_ms": float(np.percentile(ts, 95)), "fps": float(1000 / ts.mean()),
           "cpu": platform.processor() or platform.machine(), "platform": platform.platform(),
           "onnxruntime": ort.__version__}
    print(json.dumps(res, indent=2))
    print(f"\n→ {res['mean_ms']:.1f} ms por cuadro = {res['fps']:.1f} FPS (solo inferencia, sin video ni dibujo)")
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
