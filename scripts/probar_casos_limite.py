#!/usr/bin/env python
"""
Prueba automática de los casos límite de la app (Fase 4). No necesita cámara ni videos tuyos:
genera archivos de prueba en una carpeta temporal y lanza `app/run.py` sin ventana.

    python scripts/probar_casos_limite.py
    python scripts/probar_casos_limite.py --model models/deeplabv3plus.onnx

Cada caso imprime PASS/FAIL. Código de salida 0 si todo pasa.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "app" / "run.py"


def sh(args, timeout=240):
    """Ejecuta la aplicación sin interfaz y devuelve su código de salida y sus mensajes."""
    p = subprocess.run([sys.executable, str(RUN), *args], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def make_video(path, n=60, size=(640, 360)):
    """Genera un video sintético para probar la app sin depender de una cámara real."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, size)
    rng = np.random.default_rng(0)
    for i in range(n):
        f = np.full((size[1], size[0], 3), 110, np.uint8) + rng.integers(0, 25, (size[1], size[0], 3), dtype=np.uint8)
        cv2.ellipse(f, (100 + i * 5, 250), (50, 25), 0, 0, 360, (40, 40, 40), -1)
        vw.write(f)
    vw.release()


def main():
    """Crea entradas válidas y defectuosas, ejecuta cada caso y falla si alguno no cumple."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    a = ap.parse_args()
    if not Path(a.model).is_file():
        sys.exit(f"Falta el modelo {a.model}. Cópialo a models/ o usa --model.")
    base = ["--model", a.model, "--no-display"]
    tmp = Path(tempfile.mkdtemp(prefix="vialvision_test_"))
    ok_video = tmp / "ok.avi"
    make_video(ok_video)
    data = ok_video.read_bytes()
    (tmp / "corrupto.avi").write_bytes(data[: len(data) // 2] + os.urandom(150_000) + data[len(data) // 2 + 150_000:])
    (tmp / "vacio.avi").write_bytes(b"")
    (tmp / "basura.mp4").write_bytes(os.urandom(5000))
    fotos = tmp / "fotos"
    fotos.mkdir()
    cv2.imwrite(str(fotos / "a.jpg"), np.full((480, 640, 3), 120, np.uint8))
    cv2.imwrite(str(fotos / "gris.png"), np.full((300, 300), 90, np.uint8))        # 1 canal
    cv2.imwrite(str(fotos / "alfa.png"), np.full((300, 300, 4), 90, np.uint8))     # 4 canales
    (fotos / "rota.jpg").write_bytes(b"no soy una imagen")

    casos = []

    def caso(nombre, args, rc_esperado, debe_contener, no_debe=("Traceback",)):
        """Comprueba código de salida y fragmentos esperados en la respuesta de la app."""
        rc, out = sh(base + args)
        ok = rc == rc_esperado and all(s in out for s in debe_contener) and not any(s in out for s in no_debe)
        casos.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {nombre}  (rc={rc})")
        if not ok:
            print("   salida:", out.strip().splitlines()[-6:])

    caso("video normal", ["--source", str(ok_video), "--max-frames", "25"], 0, ["Resumen", "FPS extremo a extremo"])
    caso("archivo inexistente", ["--source", str(tmp / "nada.mp4")], 2, ["No existe el archivo"])
    caso("archivo vacío", ["--source", str(tmp / "vacio.avi")], 2, ["vacío"])
    caso("archivo que no es video", ["--source", str(tmp / "basura.mp4")], 2, ["corrupto o formato no soportado"])
    caso("video corrupto a media reproducción", ["--source", str(tmp / "corrupto.avi")], 0, ["Resumen"])
    caso("carpeta con imagen rota, gris y con alfa", ["--source", str(fotos)], 0, ["imagen ilegible", "cuadros: 3"])
    caso("cámara inexistente", ["--source", "7"], 2, ["No se pudo abrir la cámara"])
    caso("modelo inexistente", ["--source", str(ok_video), "--model", str(tmp / "no.onnx")], 2, ["No encuentro el modelo"])
    caso("umbral extremo (conf 1.0 -> sin detecciones)", ["--source", str(ok_video), "--max-frames", "15", "--conf", "1.0"], 0, ["Resumen"])
    caso("umbral 0 y área 0 con --show-all", ["--source", str(ok_video), "--max-frames", "15", "--conf", "0", "--min-area", "0", "--show-all"], 0, ["Resumen"])
    caso("escribir video de salida", ["--source", str(ok_video), "--max-frames", "15", "--out", str(tmp / "s.mp4")], 0, ["Resumen"])
    print(f"\nArchivos de prueba en {tmp}")
    print(f"{sum(casos)}/{len(casos)} casos OK")
    sys.exit(0 if all(casos) else 1)


if __name__ == "__main__":
    main()
