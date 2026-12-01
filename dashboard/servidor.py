#!/usr/bin/env python
"""
Dashboard en vivo (Fase 5): servidor local que muestra el mapa y permite RASTREAR desde el navegador.

    python dashboard/servidor.py                  # abre http://localhost:8765
    python dashboard/servidor.py --puerto 9000 --model models/deeplabv3plus_288x512.onnx --no-abrir

Flujo: el botón «Iniciar rastreo en vivo» pide permiso de cámara y GPS al navegador; cada ~100 ms el navegador envía un
cuadro (JPEG) y su ubicación; este servidor corre el MISMO detector y el MISMO registrador de la app (confianza >= --conf,
área >= --min-area, persistencia, eliminación de duplicados) y guarda en registros/detecciones.csv (+ capturas).
Solo escucha en 127.0.0.1 (nadie más en tu red puede verlo). Cámara y GPS del navegador exigen http://localhost (o https).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from app.detector import Detector, draw  # noqa: E402
from app.gps import DEFAULT_LAT, DEFAULT_LON, Fix, FixedGPS, GPSManager  # noqa: E402
from app.registro import Registrador  # noqa: E402

MAX_FRAME_BYTES = 8_000_000


class BrowserGPS:
    """Ubicación que manda el navegador (navigator.geolocation). Si no llega nada reciente, GPSManager usa el respaldo."""

    def __init__(self, stale_s=10.0):
        """Define cuánto tiempo puede reutilizarse una coordenada recibida del navegador."""
        self.stale_s, self._last = stale_s, None

    def update(self, lat, lon):
        """Guarda la coordenada del navegador junto con la hora de recepción."""
        self._last = (lat, lon, time.time())

    def fix(self, t=None) -> Fix:
        """Devuelve la última coordenada reciente o una lectura inválida para activar el respaldo."""
        if self._last and time.time() - self._last[2] <= self.stale_s:
            return Fix(self._last[0], self._last[1], "navegador", True)
        return Fix(None, None, "navegador", False)

    def close(self):
        """Implementa la interfaz GPS; el navegador no tiene recursos del servidor que cerrar."""
        pass


class Estado:
    """Mantiene el modelo, la sesión GPS y el registrador compartidos por las peticiones."""

    def __init__(self, a):
        """Inicializa el estado de sesión y conserva las opciones del servidor."""
        self.a = a
        self.csv = Path(a.csv)
        self.lock = threading.Lock()
        self.det = None
        self.det_error = None
        self.reg = None
        self.gps = None
        self.t0 = 0.0
        self.frames = 0

    def cargar_modelo(self):
        """Carga el detector una sola vez y conserva el error para reportarlo al navegador."""
        with self.lock:
            if self.det is not None:
                return True
            try:
                self.det = Detector(self.a.model, conf=self.a.conf, min_area=self.a.min_area, threads=self.a.threads)
                self.det_error = None
            except Exception as e:
                self.det, self.det_error = None, f"{type(e).__name__}: {e}"
            return self.det is not None

    def iniciar(self):
        """Inicia una sesión de rastreo con GPS del navegador y respaldo fijo."""
        if not self.cargar_modelo():
            raise RuntimeError(self.det_error)
        with self.lock:
            self.gps = BrowserGPS()
            mgr = GPSManager(self.gps, FixedGPS(self.a.lat, self.a.lon, "respaldo"))
            self.reg = Registrador(self.csv, mgr, persistencia=self.a.persistencia, dedup_m=self.a.dedup_m,
                                   dedup_s=self.a.dedup_s, capturas=not self.a.sin_capturas,
                                   revisar=tuple(self.a.revisar.split(",")), modelo=Path(self.a.model).name,
                                   fuente_video="navegador")
            self.t0, self.frames = time.time(), 0

    def detener(self):
        """Desactiva el registrador y el GPS de navegador de la sesión actual."""
        with self.lock:
            self.reg, self.gps = None, None

    def filas(self):
        """Lee el CSV y devuelve solo filas con ID y coordenadas numéricas válidas."""
        if not self.csv.is_file():
            return []
        out = []
        with open(self.csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    float(r["lat"]), float(r["lon"]), int(r["id"])
                except (KeyError, ValueError, TypeError):
                    continue
                out.append(r)
        return out

    def procesar(self, jpeg: bytes, lat, lon):
        """Decodifica un cuadro, corre la inferencia y devuelve detecciones y registros nuevos."""
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("imagen ilegible")
        with self.lock:
            if self.reg is None:
                raise PermissionError("no hay rastreo activo")
            if lat is not None and lon is not None:
                self.gps.update(lat, lon)
            res = self.det.infer(frame)
            valid = res.valid
            out = draw(frame, res) if valid else frame
            self.frames += 1
            nuevos = self.reg.update(time.time() - self.t0, valid, out, self.frames)
            dets = [dict(clase=d.name, conf=round(d.conf, 3), area=round(d.area_pct, 2), valida=bool(d.valid))
                    for d in res.detections]
            return dict(detecciones=dets, nuevos=nuevos, modelo_ms=round(res.t_pre_ms + res.t_infer_ms + res.t_post_ms, 1))


def crear_handler(est: Estado):
    """Crea el manejador HTTP que sirve la interfaz y procesa sus solicitudes API."""
    index = (HERE / "web" / "index.html").read_text(encoding="utf-8")

    class H(BaseHTTPRequestHandler):
        """Atiende archivos del dashboard y operaciones de consulta o rastreo en vivo."""

        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):          # sin ruido por cada cuadro
            """Suprime el registro HTTP por cada cuadro para no saturar la consola."""
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8", extra=None):
            """Envía una respuesta HTTP con tipo, longitud y encabezados comunes."""
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            """Serializa un objeto como JSON y delega el envío al helper común."""
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _file(self, path: Path):
            """Sirve un archivo existente o responde 404 cuando no está disponible."""
            if not path.is_file():
                return self._send(404, b"no encontrado", "text/plain; charset=utf-8")
            ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
                     ".ico": "image/x-icon", ".webp": "image/webp"}.get(path.suffix.lower(), "application/octet-stream")
            self._send(200, path.read_bytes(), ctype)

        def do_GET(self):
            """Resuelve la página principal, APIs de lectura, favicon y recursos estáticos."""
            p = unquote(urlparse(self.path).path)
            if p in ("/", "/index.html"):
                boot = json.dumps({"mode": "server", "rows": [], "sinMapa": False}).replace("</", "<\\/")
                return self._send(200, index.replace("/*VV_BOOT*/", "window.VV_BOOT=" + boot + ";").encode("utf-8"),
                                  "text/html; charset=utf-8")
            if p == "/api/registros":
                return self._json({"rows": est.filas()})
            if p == "/api/estado":
                ok = est.cargar_modelo()
                return self._json({"modelo_ok": ok, "modelo_error": est.det_error, "activo": est.reg is not None})
            if p == "/favicon.png":
                return self._file(HERE / "favicon.png")
            if p.startswith("/assets/"):
                return self._file(HERE / "assets" / Path(p).name)
            if p.startswith("/capturas/"):
                return self._file(est.csv.parent / "capturas" / Path(p).name)
            self._send(404, b"no encontrado", "text/plain; charset=utf-8")

        def do_POST(self):
            """Procesa el inicio/cierre de sesión y los cuadros enviados durante el rastreo."""
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_FRAME_BYTES:
                    return self._json({"error": "cuadro demasiado grande"}, 413)
                body = self.rfile.read(n) if n else b""
                if p == "/api/sesion":
                    acc = json.loads(body or b"{}").get("accion")
                    if acc == "start":
                        est.iniciar()
                    elif acc == "stop":
                        est.detener()
                    else:
                        return self._json({"error": "acción desconocida"}, 400)
                    return self._json({"ok": True})
                if p == "/api/frame":
                    def num(h):
                        """Lee una cabecera como número finito; devuelve None si no es válida."""
                        try:
                            v = float(self.headers.get(h))
                            return v if v == v else None
                        except (TypeError, ValueError):
                            return None
                    lat, lon = num("X-Lat"), num("X-Lon")
                    if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
                        lat = lon = None
                    return self._json(est.procesar(body, lat, lon))
                self._json({"error": "ruta desconocida"}, 404)
            except PermissionError as e:
                self._json({"error": str(e)}, 409)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    return H


def main():
    """Lee opciones, inicia el servidor local y abre el dashboard si se solicita."""
    ap = argparse.ArgumentParser(description="Dashboard en vivo de VialVision GDL")
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    ap.add_argument("--csv", default=str(ROOT / "registros" / "detecciones.csv"))
    ap.add_argument("--conf", type=float, default=0.70)
    ap.add_argument("--min-area", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--persistencia", type=int, default=3)
    ap.add_argument("--dedup-m", type=float, default=15.0)
    ap.add_argument("--dedup-s", type=float, default=20.0)
    ap.add_argument("--revisar", default="reductor")
    ap.add_argument("--sin-capturas", action="store_true")
    ap.add_argument("--lat", type=float, default=DEFAULT_LAT, help="ubicación de respaldo si el navegador no da GPS")
    ap.add_argument("--lon", type=float, default=DEFAULT_LON)
    ap.add_argument("--no-abrir", action="store_true", help="no abrir el navegador automáticamente")
    a = ap.parse_args()
    est = Estado(a)
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), crear_handler(est))
    except OSError as e:
        print(f"ERROR: no se pudo abrir el puerto {a.puerto} ({e}). ¿Ya hay otro servidor? Prueba --puerto {a.puerto + 1}.")
        return 2
    srv.daemon_threads = True
    url = f"http://localhost:{a.puerto}"
    print(f"Dashboard: {url}   (Ctrl+C para cerrar)")
    print(f"Registros: {est.csv} | modelo: {a.model} | conf>={a.conf:.2f} area>={a.min_area}%")
    if not Path(a.model).is_file():
        print("aviso: no encuentro el modelo; el mapa funciona, pero el rastreo en vivo no.")
    if not a.no_abrir:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
