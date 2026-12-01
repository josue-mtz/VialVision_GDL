#!/usr/bin/env python
"""
Prueba varias configuraciones de hilos de la app y dice cuál da más FPS EN TU LAPTOP.

    python scripts/ajustar_rendimiento.py --source tu_video.mp4 --hardware "Intel Core i7-10610U, 32 GB, Windows 11"

Cada configuración corre `app/run.py --benchmark` (sin ventana, 120 cuadros). Tarda unos minutos.
Hazlo con la laptop conectada a la corriente, en modo de alto rendimiento y con el resto de programas cerrados.
Al final imprime la tabla y el comando recomendado.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "app" / "run.py"

CONFIGS = [  # (nombre, args)
    ("por defecto (ORT auto, OpenCV 1 hilo)", []),
    ("ORT 4 hilos", ["--threads", "4"]),
    ("ORT 3 hilos", ["--threads", "3"]),
    ("ORT 2 hilos", ["--threads", "2"]),
    ("ORT 4 hilos sin espera activa", ["--threads", "4", "--no-spin"]),
    ("ORT 3 hilos sin espera activa", ["--threads", "3", "--no-spin"]),
    ("ORT auto sin espera activa", ["--no-spin"]),
    ("ORT 8 hilos", ["--threads", "8"]),
    ("ORT 6 hilos sin espera activa", ["--threads", "6", "--no-spin"]),
]


def main():
    """Ejecuta varias configuraciones de hilos y recomienda la de mayor FPS."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus.onnx"))
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--hardware", default="")
    a = ap.parse_args()
    rows = []
    for nombre, extra in CONFIGS:
        with tempfile.TemporaryDirectory() as td:
            js = Path(td) / "s.json"
            cmd = [sys.executable, str(RUN), "--source", a.source, "--model", a.model, "--benchmark",
                   "--frames", str(a.frames), "--stats", str(js), "--hardware", a.hardware, *extra]
            print(f"-> {nombre} ...", flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True)
            if not js.exists():
                print("   falló:", (p.stdout + p.stderr).strip().splitlines()[-3:])
                continue
            s = json.loads(js.read_text(encoding="utf-8"))
            rows.append((nombre, extra, s["fps_extremo_a_extremo"], s["modelo_ms_media"], s["latencia_ms_p95"]))
            print(f"   {s['fps_extremo_a_extremo']} FPS | modelo {s['modelo_ms_media']} ms | p95 {s['latencia_ms_p95']} ms", flush=True)
    if not rows:
        sys.exit("Ninguna configuración funcionó.")
    rows.sort(key=lambda r: -r[2])
    print("\n| configuración | FPS | modelo (ms) | p95 (ms) |\n|---|---|---|---|")
    for n, _, f, m, p95 in rows:
        print(f"| {n} | {f} | {m} | {p95} |")
    best = rows[0]
    print(f"\nMejor: {best[0]} -> {best[2]} FPS ({'CUMPLE' if best[2] >= 10 else 'NO cumple'} la meta de 10 FPS)")
    print("Comando:  python app/run.py --source", a.source, " ".join(best[1]))
    base = [r for r in rows if r[0].startswith("por defecto")]
    if base and base[0][2] < 0.8 * best[2]:
        print("Nota: la configuración por defecto rinde bastante menos; usa los argumentos del comando recomendado.")


if __name__ == "__main__":
    main()
