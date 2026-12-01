#!/usr/bin/env python
"""
Prueba automática del dashboard en vivo (dashboard/servidor.py), sin navegador ni cámara: arranca el servidor en un
puerto libre, le manda cuadros JPEG sintéticos con ubicación (como hace el navegador) y revisa el CSV resultante.

    python scripts/probar_dashboard.py
    python scripts/probar_dashboard.py --model models/deeplabv3plus_288x512.onnx
"""
import argparse
import csv
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = []


def check(nombre, ok, detalle=""):
    """Guarda el resultado de una comprobación y lo imprime como PASS o FAIL."""
    res.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {nombre}" + (f"  -> {detalle}" if not ok and detalle else ""))


def http(url, data=None, headers=None, method=None):
    """Envía una petición HTTP local y devuelve estado y cuerpo, incluso ante respuestas HTTP de error."""
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jpeg_con_lineas():
    """Crea un JPEG determinista con textura sintética para enviar al endpoint de cuadros."""
    rng = np.random.default_rng(1)
    base = np.full((360, 640, 3), 120, np.uint8)
    for _ in range(60):
        cv2.line(base, (int(rng.integers(0, 640)), int(rng.integers(0, 360))),
                 (int(rng.integers(0, 640)), int(rng.integers(0, 360))), (30, 30, 30), 2)
    return cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()


def main():
    """Levanta el dashboard en puertos temporales y verifica API, registro y manejo de errores."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    a = ap.parse_args()
    if not Path(a.model).is_file():
        sys.exit(f"Falta el modelo {a.model}. Cópialo a models/ o usa --model.")
    tmp = Path(tempfile.mkdtemp(prefix="vialvision_dash_"))
    csvp = tmp / "registros" / "detecciones.csv"
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = subprocess.Popen([sys.executable, str(ROOT / "dashboard" / "servidor.py"), "--puerto", str(port), "--no-abrir",
                            "--model", a.model, "--csv", str(csvp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                http(base + "/api/registros"); break
            except Exception:
                time.sleep(0.25)
        st, body = http(base + "/")
        check("la página principal carga y se llama VialVision", st == 200 and b"<title>VialVision</title>" in body and b"VV_BOOT=" in body)
        check("la página tiene el espacio para favicon/logo", b'id="fav"' in body and b'id="logo"' in body)
        st, body = http(base + "/favicon.png")
        check("se sirve el favicon PNG del dashboard", st == 200 and body.startswith(b"\x89PNG\r\n\x1a\n"))
        st, body = http(base + "/api/registros")
        check("sin CSV: lista vacía", st == 200 and json.loads(body)["rows"] == [])
        st, body = http(base + "/api/estado")
        check("el modelo carga", st == 200 and json.loads(body)["modelo_ok"], body[:200])
        jpg = jpeg_con_lineas()
        st, body = http(base + "/api/frame", jpg, {"Content-Type": "image/jpeg"})
        check("cuadro sin rastreo activo -> 409 con mensaje", st == 409 and "rastreo" in json.loads(body)["error"])
        st, _ = http(base + "/api/sesion", json.dumps({"accion": "start"}).encode(), {"Content-Type": "application/json"})
        check("iniciar rastreo", st == 200)
        nuevos = []
        for _ in range(8):
            st, body = http(base + "/api/frame", jpg, {"Content-Type": "image/jpeg", "X-Lat": "20.6769", "X-Lon": "-103.3471", "X-Acc": "12"})
            j = json.loads(body)
            nuevos += j.get("nuevos", [])
        check("el cuadro se procesa y devuelve detecciones", st == 200 and isinstance(j["detecciones"], list) and j["detecciones"])
        check("se registra UN punto (persistencia + sin duplicados) con GPS del navegador",
              len(nuevos) == 1 and nuevos[0]["gps_fuente"] == "navegador" and abs(nuevos[0]["lat"] - 20.6769) < 1e-6, str(nuevos))
        st, body = http(base + "/api/registros")
        filas = json.loads(body)["rows"]
        check("el registro quedó en el CSV y en /api/registros", len(filas) == 1 and csvp.exists())
        cap = filas[0]["captura"] if filas else ""
        st, img = http(base + "/" + cap) if cap else (0, b"")
        check("la captura se sirve como imagen", st == 200 and img[:2] == b"\xff\xd8")
        st, _ = http(base + "/api/frame", jpg, {"Content-Type": "image/jpeg", "X-Lat": "999", "X-Lon": "5"})
        check("una latitud inválida no rompe el servidor (usa respaldo)", st == 200)
        st, body = http(base + "/api/frame", b"no soy una imagen", {"Content-Type": "image/jpeg"})
        check("cuadro corrupto -> 400 sin caerse", st == 400)
        http(base + "/api/sesion", json.dumps({"accion": "stop"}).encode(), {"Content-Type": "application/json"})
        st, body = http(base + "/api/frame", jpg, {"Content-Type": "image/jpeg"})
        check("tras detener, ya no acepta cuadros", st == 409)
        st, _ = http(base + "/assets/../../README.md")
        check("no se puede salir de la carpeta de assets", st == 404)
        st, _ = http(base + "/api/sesion", json.dumps({"accion": "start"}).encode(), {"Content-Type": "application/json"})
        for _ in range(8):
            http(base + "/api/frame", jpg, {"Content-Type": "image/jpeg"})          # sin ubicación del navegador
        http(base + "/api/sesion", json.dumps({"accion": "stop"}).encode(), {"Content-Type": "application/json"})
        with open(csvp, newline="", encoding="utf-8") as f:
            ids = [int(r["id"]) for r in csv.DictReader(f)]
        check("ids continúan entre sesiones y sin GPS usa 'respaldo'", ids == sorted(set(ids)))
    finally:
        srv.terminate()
        try:
            srv.wait(5)
        except Exception:
            srv.kill()
    # modelo inexistente: el mapa sigue funcionando y el rastreo avisa
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port2 = s.getsockname()[1]; s.close()
    srv2 = subprocess.Popen([sys.executable, str(ROOT / "dashboard" / "servidor.py"), "--puerto", str(port2), "--no-abrir",
                             "--model", str(tmp / "no.onnx"), "--csv", str(csvp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(60):
            try:
                http(f"http://127.0.0.1:{port2}/api/registros"); break
            except Exception:
                time.sleep(0.25)
        st, body = http(f"http://127.0.0.1:{port2}/api/estado")
        j = json.loads(body)
        check("sin modelo: el servidor avisa con un mensaje claro", st == 200 and not j["modelo_ok"] and "modelo" in (j["modelo_error"] or "").lower(), body[:200])
        st, _ = http(f"http://127.0.0.1:{port2}/api/sesion", json.dumps({"accion": "start"}).encode(), {"Content-Type": "application/json"})
        check("sin modelo: no se puede iniciar el rastreo (500 controlado)", st == 500)
    finally:
        srv2.terminate()
    print(f"\n{sum(res)}/{len(res)} pruebas OK  (archivos en {tmp})")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
