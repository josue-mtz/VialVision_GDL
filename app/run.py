#!/usr/bin/env python
"""
VialVision GDL — Fase 4: motor de inferencia en tiempo real (video o cámara), cuadro por cuadro.

UN SOLO COMANDO (desde la raíz del repo):
    python app/run.py --source mi_video.mp4          # video
    python app/run.py --source 0                     # cámara web (0, 1, ...)
    python app/run.py --source fotos/            # carpeta de imágenes (como secuencia)

Teclas:  q/ESC salir · p o espacio pausa · , y . velocidad del video (más lento / más rápido) · +/- umbral de confianza ±5 % · m máscaras · a ver también las de baja confianza
         s captura de pantalla (eval/capturas/)  · barras "conf %" y "area x0.1%" en la ventana.

Medición de rendimiento sin ventana (para documentar el hardware):
    python app/run.py --source mi_video.mp4 --benchmark --hardware "Intel Core i7-10610U, 32 GB, Windows 11"

Casos límite resueltos (no hay tracebacks de cara al usuario):
  - archivo inexistente / video que no abre / modelo faltante -> mensaje claro y código de salida 2
  - video corrupto a media reproducción -> salta cuadros dañados y termina limpio si no se recupera
  - cámara desconectada -> muestra aviso, reintenta (--reconnect-seconds) y termina limpio
  - cuadros vacíos, en gris o con canal alfa -> se normalizan o se descartan
  - sin detecciones -> el HUD dice "Sin danos detectados"
  - sin pantalla disponible -> pasa solo a modo sin ventana
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.detector import CLASSES, COLORS_BGR, Detector, draw, to_bgr3  # noqa: E402
from app.gps import DEFAULT_LAT, DEFAULT_LON, build_gps  # noqa: E402
from app.registro import Registrador  # noqa: E402

try:                                         # consola de Windows (cp1252): nunca fallar por un carácter
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

WIN = "VialVision GDL"
IMG_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp"}
FPS_GOAL = 10.0
LAT_GOAL_MS = 100.0
WARMUP = 10                                   # cuadros que no cuentan en las estadísticas


def log(msg):
    """Imprime un mensaje inmediatamente para que el estado aparezca en la consola."""
    print(msg, flush=True)


# ============================================================ fuentes de video
class SourceError(Exception):
    """Error legible al abrir o leer una fuente de video no disponible."""

    pass


class FrameSource:
    """Lee cuadros de cámara / archivo / carpeta. read() -> ('frame', img) | ('status', texto) | ('end', motivo)."""

    def __init__(self, spec: str, loop=False, reconnect_s=10.0, max_bad=30):
        """Detecta el tipo de fuente, configura reintentos y prepara su lector."""
        self.spec, self.loop, self.reconnect_s, self.max_bad = spec, loop, reconnect_s, max_bad
        self.cap = None
        self.images = []
        self.idx = 0
        self.skipped = 0
        self.frames_read = 0
        self.bad = 0
        self.lost_since = None
        self.last_reopen = 0.0
        self.fps = 0.0
        if spec.isdigit():
            self.kind = "camera"
        elif Path(spec).is_dir():
            self.kind = "dir"
        elif "://" in spec:
            self.kind = "url"
        else:
            self.kind = "file"
        self._open()

    # -- apertura
    def _open_cap(self):
        """Abre la cámara o archivo con OpenCV y devuelve None si no se pudo abrir."""
        if self.kind == "camera":
            idx = int(self.spec)
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(self.spec)
        return cap if cap is not None and cap.isOpened() else None

    def _open(self):
        """Valida la fuente y prepara una carpeta de imágenes o un objeto VideoCapture."""
        if self.kind == "dir":
            self.images = sorted(p for p in Path(self.spec).iterdir() if p.suffix.lower() in IMG_EXT)
            if not self.images:
                raise SourceError(f"La carpeta '{self.spec}' no tiene imágenes ({', '.join(sorted(IMG_EXT))}).")
            self.fps = 0.0
            return
        if self.kind == "file":
            p = Path(self.spec)
            if not p.exists():
                raise SourceError(f"No existe el archivo de video: {self.spec}")
            if p.stat().st_size == 0:
                raise SourceError(f"El archivo está vacío: {self.spec}")
        self.cap = self._open_cap()
        if self.cap is None:
            if self.kind == "camera":
                raise SourceError(f"No se pudo abrir la cámara {self.spec}. ¿Está conectada y libre? "
                                  f"Prueba otro índice (--source 1) o cierra otras apps que la usen.")
            raise SourceError(f"No se pudo abrir '{self.spec}': archivo corrupto o formato no soportado.")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # -- lectura
    def read(self):
        """Devuelve un cuadro, un estado transitorio o una razón de fin de la fuente."""
        if self.kind == "dir":
            return self._read_dir()
        ok, frame = False, None
        try:
            ok, frame = self.cap.read()
        except cv2.error:
            ok = False
        if ok and frame is not None and frame.size > 0:
            self.frames_read += 1
            self.bad = 0
            self.lost_since = None
            return "frame", frame
        return self._handle_fail()

    def _read_dir(self):
        """Lee la siguiente imagen válida de la carpeta y omite archivos ilegibles."""
        while True:
            if self.idx >= len(self.images):
                if self.loop and self.frames_read > 0:
                    self.idx = 0
                else:
                    return "end", "fin_de_carpeta"
            p = self.images[self.idx]
            self.idx += 1
            img = cv2.imread(str(p))
            if img is None or img.size == 0:
                self.skipped += 1
                log(f"  aviso: imagen ilegible, se omite: {p.name}")
                continue
            self.frames_read += 1
            return "frame", img

    def _handle_fail(self):
        """Clasifica fin/corrupción de video o intenta reconectar cámara y URL."""
        if self.kind == "file":
            pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            eof = count <= 0 or pos >= count - 2
            if eof:
                if self.loop and self.frames_read > 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.bad = 0
                    return "status", "reiniciando video"
                if self.frames_read == 0:
                    return "end", "sin_cuadros"
                return "end", "fin_de_video"
            self.bad += 1                                  # cuadro dañado a media reproducción
            self.skipped += 1
            self.cap.grab()
            if self.bad >= self.max_bad:
                return "end", "video_corrupto"
            return "status", "cuadro dañado, se omite"
        # cámara / url: tratar como desconexión
        now = time.time()
        if self.lost_since is None:
            self.lost_since = now
        if now - self.lost_since > self.reconnect_s:
            return "end", "camara_desconectada" if self.kind == "camera" else "senal_perdida"
        if now - self.last_reopen > 1.0:
            self.last_reopen = now
            try:
                self.cap.release()
            except Exception:
                pass
            time.sleep(0.2)
            cap = self._open_cap()
            if cap is not None:
                self.cap = cap
            else:
                self.cap = cv2.VideoCapture()            # objeto vacío, read() devolverá False
        time.sleep(0.05)
        return "status", f"CAMARA DESCONECTADA - reintentando ({int(now - self.lost_since)}s/{int(self.reconnect_s)}s)"

    def close(self):
        """Libera el recurso de video de OpenCV si la fuente lo abrió."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


class Reader(threading.Thread):
    """Lee en un hilo aparte: el decodificado se solapa con la inferencia.
    Archivos/carpetas: cola con bloqueo (no se pierde ningún cuadro). Cámara: solo importa el cuadro más reciente."""

    def __init__(self, src: FrameSource):
        """Prepara la cola y la política de lectura según sea una fuente en vivo o un archivo."""
        super().__init__(daemon=True)
        self.src = src
        self.live = src.kind in ("camera", "url")
        self.q = queue.Queue(maxsize=1 if self.live else 4)
        self.stop_ev = threading.Event()

    def _put(self, item):
        """Publica resultados; para fuentes en vivo descarta el cuadro viejo si la cola se llena."""
        while not self.stop_ev.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                if self.live:                            # descarta el cuadro viejo
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass

    def run(self):
        """Lee cuadros continuamente y comunica cuadros, estados, fin o errores al consumidor."""
        try:
            while not self.stop_ev.is_set():
                kind, payload = self.src.read()
                self._put((kind, payload))
                if kind == "end":
                    return
        except Exception as e:                           # nunca dejar morir el hilo en silencio
            self._put(("end", f"error_lectura: {type(e).__name__}: {e}"))

    def get(self, timeout=0.5):
        """Obtiene el siguiente elemento de la cola o devuelve None si vence la espera."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        """Solicita al hilo que termine su ciclo de lectura."""
        self.stop_ev.set()


class Worker(threading.Thread):
    """Preprocesa + infiere en un hilo; el hilo principal solo dibuja y muestra.
    Así el dibujo/ventana se solapan con el modelo (onnxruntime libera el GIL) y sube el FPS."""

    def __init__(self, reader, det, stride, display_width):
        """Configura el hilo de inferencia, el salto entre cuadros y la cola de salida."""
        super().__init__(daemon=True)
        self.reader, self.det, self.stride, self.dw = reader, det, stride, display_width
        self.q = queue.Queue(maxsize=2)
        self.stop_ev = threading.Event()
        self.n = 0
        self.consec_err = 0

    def _put(self, item):
        """Entrega resultados al hilo principal mientras este trabajador siga activo."""
        while not self.stop_ev.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def run(self):
        """Prepara cada cuadro, ejecuta inferencia cuando corresponde y reporta errores."""
        try:
            while not self.stop_ev.is_set():
                item = self.reader.get(timeout=0.2)
                if item is None:
                    continue
                kind, payload = item
                if kind != "frame":
                    self._put((kind, payload, None, False))
                    if kind == "end":
                        return
                    continue
                try:
                    frame = to_bgr3(payload)
                except ValueError:
                    self._put(("bad", None, None, True))
                    continue
                H, W = frame.shape[:2]
                if W > self.dw:
                    frame = cv2.resize(frame, (self.dw, int(H * self.dw / W)), interpolation=cv2.INTER_AREA)
                res, err = None, False
                if self.n % self.stride == 0:
                    try:
                        res = self.det.infer(frame)
                        self.consec_err = 0
                    except Exception as e:                       # un cuadro malo no tumba la app
                        err = True
                        self.consec_err += 1
                        log(f"  aviso: falló la inferencia en un cuadro ({type(e).__name__}: {e})")
                        if self.consec_err >= 10:
                            self._put(("end", "errores_de_inferencia_repetidos", None, True))
                            return
                self.n += 1
                self._put(("frame", frame, res, err))
        except Exception as e:
            self._put(("end", f"error_interno: {type(e).__name__}: {e}", None, True))

    def get(self, timeout=0.5):
        """Obtiene un resultado del trabajador o devuelve None al vencer la espera."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        """Solicita al trabajador que finalice."""
        self.stop_ev.set()


# ============================================================ HUD
SPEEDS = ["0.25", "0.5", "1", "2", "4", "max"]          # velocidades de reproducción de video (x del ritmo original)


def put(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    """Texto con contorno negro. El contorno se hace con copias desplazadas (mismo grosor) para que
    el ancho del texto no cambie: con un grosor distinto OpenCV 5 espacia diferente las letras."""
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def hud(img, fps, lat_ms, infer_ms, det, hw_text, status="", paused=False, n_valid=0, names=""):
    """Dibuja sobre el cuadro el rendimiento, umbrales, estado, daños y leyenda."""
    h, w = img.shape[:2]
    pan = img.copy()
    cv2.rectangle(pan, (0, 0), (w, 74), (20, 20, 20), -1)
    cv2.addWeighted(pan, 0.65, img, 0.35, 0, img)
    ok = fps >= FPS_GOAL or (lat_ms and lat_ms <= LAT_GOAL_MS)
    col = (80, 220, 80) if ok else (60, 60, 255)
    put(img, f"FPS {fps:5.1f}   latencia {lat_ms:5.1f} ms   (modelo {infer_ms:5.1f} ms)   meta >=10 FPS: "
             f"{'OK' if ok else 'NO'}", (8, 20), col, 0.6, 1)
    put(img, f"conf >= {det.conf * 100:.0f}%   area >= {det.min_area:.2f}%   {Path(det.model_path).stem} "
             f"{det.w}x{det.h}   {'PAUSA' if paused else ''}", (8, 42))
    if n_valid:
        put(img, f"Dano detectado: {names}", (8, 64), (0, 200, 255), 0.6, 1)
    else:
        put(img, "Sin danos detectados", (8, 64), (200, 200, 200), 0.6, 1)
    put(img, hw_text, (8, h - 8), (220, 220, 220), 0.45)
    if status:
        (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x, y = max((w - tw) // 2, 5), h // 2
        cv2.rectangle(img, (x - 10, y - th - 12), (x + tw + 10, y + 12), (0, 0, 160), -1)
        put(img, status, (x, y), (255, 255, 255), 0.8, 2)
    # leyenda de colores
    x = w - 175
    for i in range(1, len(CLASSES)):
        c = tuple(int(v) for v in COLORS_BGR[i])
        cv2.rectangle(img, (x, 82 + 18 * (i - 1)), (x + 12, 94 + 18 * (i - 1)), c, -1)
        put(img, CLASSES[i], (x + 18, 93 + 18 * (i - 1)), (255, 255, 255), 0.42)
    return img


def placeholder(w, h, text):
    """Crea un cuadro oscuro con texto para mostrar estados sin imagen disponible."""
    img = np.full((h, w, 3), 30, np.uint8)
    put(img, text, (20, h // 2), (255, 255, 255), 0.8, 2)
    return img


# ============================================================ estadísticas
class Stats:
    """Acumula medidas de latencia, rendimiento, cuadros válidos y errores."""

    def __init__(self):
        """Inicializa acumuladores; descarta los primeros cuadros como calentamiento."""
        self.lat, self.inf, self.loop_t = [], [], []
        self.t_first = self.t_last = None
        self.n = 0
        self.n_valid_frames = 0
        self.errors = 0

    def add(self, lat_ms, infer_ms, valid):
        """Registra una muestra después del calentamiento y cuenta detecciones válidas."""
        self.n += 1
        if self.n <= WARMUP:
            return
        now = time.perf_counter()
        if self.t_first is None:
            self.t_first = now
        self.t_last = now
        self.lat.append(lat_ms)
        self.inf.append(infer_ms)
        self.n_valid_frames += int(valid)

    def summary(self, extra):
        """Calcula FPS y percentiles, y combina las métricas con metadatos adicionales."""
        lat = np.array(self.lat) if self.lat else np.array([0.0])
        inf = np.array(self.inf) if self.inf else np.array([0.0])
        counted = len(self.lat)
        wall = (self.t_last - self.t_first) if counted > 1 else 0.0
        fps = (counted - 1) / wall if wall > 0 else 0.0
        out = dict(
            frames_procesados=self.n, frames_medidos=counted,
            fps_extremo_a_extremo=round(fps, 2),
            latencia_ms_media=round(float(lat.mean()), 1), latencia_ms_p50=round(float(np.percentile(lat, 50)), 1),
            latencia_ms_p95=round(float(np.percentile(lat, 95)), 1),
            modelo_ms_media=round(float(inf.mean()), 1), modelo_ms_p95=round(float(np.percentile(inf, 95)), 1),
            pct_frames_dentro_de_100ms=round(100 * float((lat <= LAT_GOAL_MS).mean()), 1),
            frames_con_dano_valido=self.n_valid_frames, errores_de_inferencia=self.errors,
            cumple_10fps=(bool(fps >= FPS_GOAL or float(lat.mean()) <= LAT_GOAL_MS) if counted >= 2 else None),
        )
        out.update(extra)
        return out


def hardware_info(args, det):
    """Recopila versiones, procesador, sistema operativo y configuración de ONNX Runtime."""
    import onnxruntime as ort
    return dict(
        descripcion=args.hardware or "(sin especificar: usa --hardware \"CPU, RAM, SO\")",
        cpu=platform.processor(), nucleos_logicos=os.cpu_count(), so=platform.platform(),
        python=platform.python_version(), onnxruntime=ort.__version__, opencv=cv2.__version__,
        proveedores=["CPUExecutionProvider"], hilos_ort=det.threads or "auto", ort_spinning=det.spin, hilos_opencv=cv2.getNumThreads(),
    )


# ============================================================ principal
def parse():
    """Define y procesa las opciones de la demo, incluyendo video, rendimiento, GPS y registro."""
    ap = argparse.ArgumentParser(description="VialVision GDL — detección de daños viales en tiempo real")
    ap.add_argument("--source", default="0", help="video (ruta/URL), índice de cámara (0, 1...) o carpeta de imágenes")
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    ap.add_argument("--conf", type=float, default=0.70, help="confianza mínima (0-1) para considerar válida una detección")
    ap.add_argument("--min-area", type=float, default=0.5, help="área mínima de la clase, %% del cuadro")
    ap.add_argument("--stride", type=int, default=1, help="inferir 1 de cada N cuadros (plan B si no llega a 10 FPS)")
    ap.add_argument("--threads", type=int, default=0, help="hilos de ONNX Runtime (0 = automático)")
    ap.add_argument("--no-spin", action="store_true", help="ORT sin espera activa entre hilos (prueba si el FPS sube)")
    ap.add_argument("--cv-threads", type=int, default=1, help="hilos internos de OpenCV (1 = no compite con el modelo)")
    ap.add_argument("--display-width", type=int, default=960, help="ancho máximo de la ventana/video de salida")
    ap.add_argument("--out", default=None, help="guarda el video con las superposiciones (.mp4)")
    ap.add_argument("--no-display", action="store_true", help="sin ventana")
    ap.add_argument("--benchmark", action="store_true", help="sin ventana, N cuadros, guarda eval/fase4_rendimiento_benchmark.json")
    ap.add_argument("--frames", type=int, default=300, help="cuadros a medir en --benchmark (el video se repite si es corto)")
    ap.add_argument("--max-frames", type=int, default=0, help="detener tras N cuadros (0 = sin límite)")
    ap.add_argument("--loop", action="store_true", help="repetir el video/carpeta al terminar")
    ap.add_argument("--reconnect-seconds", type=float, default=10.0, help="cuánto reintentar si la cámara se desconecta")
    ap.add_argument("--hardware", default="", help='texto para documentar el equipo, p.ej. "Intel Core i7-10610U, 32 GB, Windows 11"')
    ap.add_argument("--stats", default=None, help="ruta del JSON de estadísticas (por defecto solo en --benchmark)")
    ap.add_argument("--vel-video", default="max", choices=["0.25", "0.5", "1", "2", "4", "max"],
                    help="velocidad inicial de reproducción de un archivo de video (x1 = ritmo original; max = lo más rápido que se pueda). "
                         "En la ventana: teclas , (más lento) y . (más rápido), o la barra 'vel'")
    ap.add_argument("--show-all", action="store_true", help="dibujar también clases bajo el umbral (marcadas '(baja)')")
    g = ap.add_argument_group("Fase 5: ubicación y registro")
    g.add_argument("--registrar", action="store_true", help="guarda en CSV cada detección válida con su ubicación")
    g.add_argument("--registro", default=str(ROOT / "registros" / "detecciones.csv"), help="CSV de salida (las capturas van a registros/capturas/)")
    g.add_argument("--gps", default="sim", help="sim | fijo | windows | archivo:RUTA.gpx/.csv | serial:COM3[@9600]")
    g.add_argument("--gps-respaldo", default="fijo", help="si el GPS no responde: fijo | sim")
    g.add_argument("--ruta", default=str(ROOT / "data" / "ruta_demo_gdl.csv"), help="ruta para --gps sim")
    g.add_argument("--velocidad", type=float, default=25.0, help="km/h de la ruta simulada")
    g.add_argument("--lat", type=float, default=DEFAULT_LAT, help="latitud de respaldo")
    g.add_argument("--lon", type=float, default=DEFAULT_LON, help="longitud de respaldo")
    g.add_argument("--persistencia", type=int, default=3, help="cuadros inferidos seguidos que debe aparecer la clase para registrarla")
    g.add_argument("--dedup-m", type=float, default=15.0, help="no repetir la misma clase a menos de N metros...")
    g.add_argument("--dedup-s", type=float, default=20.0, help="...dentro de N segundos")
    g.add_argument("--revisar", default="reductor", help="clases que se marcan para revisión humana (separadas por coma)")
    g.add_argument("--sin-capturas", action="store_true", help="no guardar la captura del cuadro de cada registro")
    return ap.parse_args()


def main():
    """Inicializa detector y fuente, procesa cuadros y cierra recursos con un resumen final."""
    a = parse()
    if a.benchmark:
        a.no_display = True
        a.loop = True
        a.max_frames = a.max_frames or (a.frames + WARMUP)
    a.stride = max(1, a.stride)
    cv2.setNumThreads(max(0, a.cv_threads))

    # ---- modelo y fuente (errores claros, sin traceback)
    try:
        det = Detector(a.model, conf=a.conf, min_area=a.min_area, threads=a.threads, spin=not a.no_spin)
    except FileNotFoundError as e:
        log(f"ERROR: {e}\n  Copia/exporta el .onnx a models/ (ver docs/fase4_rendimiento.md) o usa --model.")
        return 2
    except Exception as e:
        log(f"ERROR: no se pudo cargar el modelo ({type(e).__name__}: {e})")
        return 2
    try:
        src = FrameSource(a.source, loop=a.loop, reconnect_s=a.reconnect_seconds)
    except SourceError as e:
        log(f"ERROR: {e}")
        return 2

    hw = hardware_info(a, det)
    hw_text = f"{a.hardware or hw['cpu']} | ORT {hw['onnxruntime']} | {hw['hilos_ort']} hilos"
    log(f"Modelo: {a.model} ({det.w}x{det.h}) | fuente: {a.source} ({src.kind}) | conf>={a.conf:.2f} area>={a.min_area}%")
    log(f"Hardware: {hw['descripcion']} | {hw['cpu']} | {hw['nucleos_logicos']} hilos lógicos")

    # ---- ubicación + registro (la demo nunca depende de la señal: hay coordenadas de respaldo)
    gps_mgr, reg = None, None
    if a.registrar:
        gps_mgr = build_gps(a.gps, a.ruta, a.velocidad, a.gps_respaldo, a.lat, a.lon, log=log)
        reg = Registrador(a.registro, gps_mgr, persistencia=a.persistencia, dedup_m=a.dedup_m, dedup_s=a.dedup_s,
                          capturas=not a.sin_capturas, revisar=a.revisar.split(","),
                          modelo=Path(a.model).name, fuente_video=str(a.source))
        log(f"Registro ACTIVO -> {a.registro} | GPS: {a.gps} (respaldo: {a.gps_respaldo}) | persistencia {a.persistencia} cuadros | "
            f"revisión humana: {a.revisar}")

    # ---- ventana (si no hay pantalla, seguimos sin ventana)
    show = not a.no_display
    speed_idx = SPEEDS.index(a.vel_video)
    deadline = None                                    # ritmo de reproducción (solo archivos de video con ventana)
    pace = src.kind == "file"

    def speed_set(i):
        """Actualiza el índice de velocidad y reinicia el reloj del ritmo de reproducción."""
        nonlocal speed_idx, deadline
        speed_idx = max(0, min(len(SPEEDS) - 1, int(i)))
        deadline = None
    if show:
        try:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            if src.kind == "file":
                cv2.createTrackbar("vel 0=x.25 5=max", WIN, SPEEDS.index(a.vel_video), len(SPEEDS) - 1,
                                   lambda v: speed_set(v))
            cv2.createTrackbar("conf %", WIN, int(round(a.conf * 100)), 100, lambda v: setattr(det, "conf", v / 100))
            cv2.createTrackbar("area x0.1%", WIN, int(round(a.min_area * 10)), 100,
                               lambda v: setattr(det, "min_area", v / 10))
        except cv2.error:
            log("aviso: no hay pantalla disponible (¿opencv-headless?). Sigo en modo sin ventana.")
            show = False

    rd = Reader(src)
    wk = Worker(rd, det, a.stride, a.display_width)
    rd.start()
    wk.start()
    stats = Stats()
    writer = None
    paused = False
    show_masks = True
    show_all = a.show_all
    last_res = None
    last_frame = None
    fps_win = deque(maxlen=30)
    t_prev = None
    end_reason = "usuario"
    shot_n = 0
    frame_idx = 0
    t_start = time.time()
    flash_text, flash_until = "", 0.0
    vfps = src.fps if 1 < src.fps < 120 else (15.0 if src.kind in ("file", "url") else 1.0)

    try:
        while True:
            item = wk.get(timeout=0.5)
            if item is None:                                          # aún no hay cuadro listo
                if show:
                    cv2.waitKey(1)
                continue
            kind, payload, res_new, err = item
            if err:
                stats.errors += 1
            if kind == "end":
                end_reason = payload
                break
            if kind == "bad":
                continue
            if kind == "status":                                      # cámara caída / cuadro dañado
                if show:
                    base = last_frame if last_frame is not None else placeholder(a.display_width, int(a.display_width * 9 / 16), "")
                    img = hud(base.copy(), 0.0, 0.0, 0.0, det, hw_text, status=payload)
                    cv2.imshow(WIN, img)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        end_reason = "usuario"
                        break
                continue
            if err and res_new is None:
                continue                                              # falló la inferencia de ese cuadro

            t0 = time.perf_counter()
            frame = payload
            frame_idx += 1
            if res_new is not None:
                last_res = res_new
            res = last_res
            if res is not None:                                        # el umbral puede cambiar con la barra en vivo
                for d in res.detections:
                    d.valid = d.conf >= det.conf and d.area_pct >= det.min_area

            out = draw(frame, res, show_all=show_all, show_masks=show_masks)
            t1 = time.perf_counter()
            infer_ms = res.t_infer_ms if res else 0.0
            model_ms = (res.t_pre_ms + res.t_infer_ms + res.t_post_ms) if res_new is not None else 0.0
            lat_ms = model_ms + (t1 - t0) * 1e3
            if t_prev is not None:
                fps_win.append(t1 - t_prev)
            t_prev = t1
            fps = len(fps_win) / sum(fps_win) if fps_win else 0.0
            valid = res.valid if res else []
            names = ", ".join(f"{d.name} {d.conf * 100:.0f}%" for d in valid)
            fx = None
            if reg is not None:
                t_vid = (time.time() - t_start) if src.kind in ("camera", "url") else frame_idx / vfps
                fx = gps_mgr.fix(t_vid)
                if res_new is not None:                                # solo cuadros realmente inferidos
                    for rec in reg.update(t_vid, valid, out, frame_idx):
                        flash_text = f"REGISTRADO #{rec['id']}: {rec['clase']} {rec['confianza'] * 100:.0f}%" + (" (revisar)" if rec["revisar"] else "")
                        flash_until = time.time() + 2.0
                        log(f"  + {flash_text} | {rec['lat']:.5f},{rec['lon']:.5f} ({rec['gps_fuente']})")
            out = hud(out, fps, lat_ms, infer_ms, det, hw_text, n_valid=len(valid), names=names)
            if reg is not None:
                put(out, f"REGISTRO ON | GPS {fx.fuente} {fx.lat:.5f},{fx.lon:.5f} | registros: {reg.n_registros}",
                    (8, out.shape[0] - 28), (120, 220, 255), 0.5)
                if time.time() < flash_until:
                    put(out, flash_text, (8, 100), (80, 255, 160), 0.7, 2)
            last_frame = out
            stats.add(lat_ms, infer_ms, bool(valid))

            if a.out:
                if writer is None:
                    fps_out = src.fps if 1 < src.fps < 120 else 15.0
                    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (out.shape[1], out.shape[0]))
                    if not writer.isOpened():
                        log(f"aviso: no se pudo crear {a.out}; sigo sin guardar video.")
                        a.out, writer = None, None
                if writer is not None:
                    writer.write(out)

            if show:
                if pace and SPEEDS[speed_idx] != "max":
                    put(out, f"vel x{SPEEDS[speed_idx]}", (out.shape[1] - 110, 22), (255, 255, 255), 0.55)
                elif pace:
                    put(out, "vel max", (out.shape[1] - 110, 22), (255, 255, 255), 0.55)
                cv2.imshow(WIN, out)
                wait_ms = 1
                if pace and SPEEDS[speed_idx] != "max":              # sostiene el ritmo original del video (x velocidad)
                    now = time.perf_counter()
                    period = 1.0 / (vfps * float(SPEEDS[speed_idx]))
                    deadline = (now if deadline is None or now - deadline > period else deadline) + period
                    wait_ms = max(1, int((deadline - now) * 1000))
                k = cv2.waitKey(wait_ms) & 0xFF
                while True:
                    if k in (27, ord("q")):
                        end_reason = "usuario"
                        raise KeyboardInterrupt
                    if k in (ord("+"), ord("=")):
                        det.conf = min(1.0, det.conf + 0.05)
                        cv2.setTrackbarPos("conf %", WIN, int(round(det.conf * 100)))
                    elif k in (ord("-"), ord("_")):
                        det.conf = max(0.0, det.conf - 0.05)
                        cv2.setTrackbarPos("conf %", WIN, int(round(det.conf * 100)))
                    elif k == ord("m"):
                        show_masks = not show_masks
                    elif k == ord("a"):
                        show_all = not show_all
                    elif k == ord("s"):
                        Path(ROOT / "eval" / "capturas").mkdir(parents=True, exist_ok=True)
                        shot_n += 1
                        p = ROOT / "eval" / "capturas" / f"captura_{int(time.time())}_{shot_n}.png"
                        cv2.imwrite(str(p), out)
                        log(f"  captura guardada: {p}")
                    elif k in (ord("p"), ord(" ")):
                        paused = not paused
                        deadline = None
                    elif k in (ord(","), ord(".")) and pace:
                        speed_idx = max(0, min(len(SPEEDS) - 1, speed_idx + (1 if k == ord(".") else -1)))
                        deadline = None
                        try:
                            cv2.setTrackbarPos("vel 0=x.25 5=max", WIN, speed_idx)
                        except cv2.error:
                            pass
                    if not paused:
                        break
                    cv2.imshow(WIN, hud(out.copy(), fps, lat_ms, infer_ms, det, hw_text, paused=True,
                                        n_valid=len(valid), names=names))
                    k = cv2.waitKey(50) & 0xFF
                    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                        end_reason = "ventana_cerrada"
                        raise KeyboardInterrupt
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    end_reason = "ventana_cerrada"
                    break

            if a.max_frames and stats.n >= a.max_frames:
                end_reason = "limite_de_cuadros"
                break
    except KeyboardInterrupt:
        if end_reason not in ("usuario", "ventana_cerrada"):
            end_reason = "interrumpido (Ctrl+C)"
    finally:
        wk.stop()
        rd.stop()
        wk.join(timeout=3)                    # que ORT termine el cuadro en curso antes de salir
        rd.join(timeout=2)
        src.close()
        if gps_mgr is not None:
            gps_mgr.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    # ---- resumen (hardware documentado + rendimiento medido)
    summary = stats.summary(dict(
        motivo_de_fin=end_reason, fuente=a.source, modelo=Path(a.model).name,
        entrada=f"{det.w}x{det.h}", conf=det.conf, area_min_pct=det.min_area, stride=a.stride,
        ancho_display=a.display_width, con_ventana=show, hardware=hw,
        cuadros_omitidos_por_dano=src.skipped,
        registro=(dict(archivo=a.registro, registros=reg.n_registros, por_clase=reg.por_clase,
                       duplicados_descartados=reg.n_duplicados, gps=a.gps, gps_respaldo=a.gps_respaldo,
                       veces_que_se_uso_respaldo=gps_mgr.used_fallback, persistencia=a.persistencia)
                  if reg is not None else None),
    ))
    log("\n=== Resumen ===")
    log(f"Fin: {end_reason} | cuadros: {summary['frames_procesados']} (medidos {summary['frames_medidos']}, "
        f"omitidos/dañados {src.skipped}, errores de inferencia {stats.errors})")
    log(f"FPS extremo a extremo: {summary['fps_extremo_a_extremo']} | latencia media {summary['latencia_ms_media']} ms "
        f"(p95 {summary['latencia_ms_p95']} ms) | solo modelo {summary['modelo_ms_media']} ms")
    if summary["cumple_10fps"] is None:
        log(f"Meta (>=10 FPS o <=100 ms): sin datos suficientes (se descartan los primeros {WARMUP} cuadros; usa un video más largo).")
    else:
        log(f"Meta (>=10 FPS o <=100 ms): {'CUMPLE' if summary['cumple_10fps'] else 'NO CUMPLE'}")
    if reg is not None:
        log(f"Registros nuevos: {reg.n_registros} {reg.por_clase} (duplicados descartados: {reg.n_duplicados}) -> {a.registro}")
    if end_reason in ("video_corrupto", "camara_desconectada", "senal_perdida", "sin_cuadros") or end_reason.startswith("error"):
        log(f"AVISO: la fuente terminó por '{end_reason}'. Revisa el archivo/cámara.")
    path = a.stats or (str(ROOT / "eval" / "fase4_rendimiento_benchmark.json") if a.benchmark else None)
    if path and summary["frames_medidos"] > 0:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"Estadísticas guardadas en {path}")
    return 0 if end_reason not in ("sin_cuadros",) else 2


if __name__ == "__main__":
    sys.exit(main())
