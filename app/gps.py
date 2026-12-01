"""
Módulo de ubicación (Fase 5). La demo NUNCA debe depender de la señal GPS (interiores, túneles):
cada proveedor devuelve un `Fix` y el `GPSManager` cae a coordenadas de respaldo si el principal no responde.

Proveedores:
  sim              ruta simulada a velocidad constante sobre un CSV/GPX de puntos (por defecto data/ruta_demo_gdl.csv)
  archivo:RUTA     igual, pero con tu propio recorrido (CSV lat,lon[,t] o GPX grabado con el celular)
  serial:COM3[@9600]  módulo GPS USB que habla NMEA (necesita pyserial)
  fijo             coordenadas fijas (--lat/--lon; por defecto el Centro de Guadalajara)

La columna `gps_fuente` del registro dice de dónde salió cada punto: gps | simulado | archivo | respaldo.
"""
from __future__ import annotations

import bisect
import csv
import math
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_LAT, DEFAULT_LON = 20.6769, -103.3471     # Catedral / Centro de Guadalajara (aprox.)


@dataclass
class Fix:
    """Posición GPS y metadatos sobre su origen y validez."""

    lat: float | None
    lon: float | None
    fuente: str
    ok: bool = True


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Calcula la distancia aproximada en metros entre dos coordenadas terrestres."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ------------------------------------------------------------------ lectura de rutas
def load_route(path):
    """CSV (columnas lat,lon y opcional t en segundos) o GPX. Devuelve (puntos[(lat,lon)], tiempos|None)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"No encuentro la ruta: {path}")
    pts, times = [], []
    if p.suffix.lower() == ".gpx":
        root = ET.parse(p).getroot()
        for el in root.iter():
            tag = el.tag.rsplit("}", 1)[-1]
            if tag in ("trkpt", "rtept") and "lat" in el.attrib and "lon" in el.attrib:
                pts.append((float(el.attrib["lat"]), float(el.attrib["lon"])))
                ts = None
                for ch in el:
                    if ch.tag.rsplit("}", 1)[-1] == "time" and ch.text:
                        try:
                            ts = datetime.fromisoformat(ch.text.strip().replace("Z", "+00:00")).timestamp()
                        except ValueError:
                            ts = None
                times.append(ts)
    else:
        with open(p, newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            cols = {c.strip().lower(): c for c in (rd.fieldnames or [])}
            latc = cols.get("lat") or cols.get("latitud")
            lonc = cols.get("lon") or cols.get("lng") or cols.get("longitud")
            if not latc or not lonc:
                raise ValueError(f"{path}: el CSV necesita columnas lat y lon")
            tc = cols.get("t")
            for r in rd:
                try:
                    pts.append((float(r[latc]), float(r[lonc])))
                except (TypeError, ValueError):
                    continue
                try:
                    times.append(float(r[tc]) if tc and r[tc] not in ("", None) else None)
                except ValueError:
                    times.append(None)
    if len(pts) < 2:
        raise ValueError(f"{path}: la ruta necesita al menos 2 puntos")
    ok_t = all(t is not None for t in times) and all(b > a for a, b in zip(times, times[1:]))
    if ok_t:
        t0 = times[0]
        times = [t - t0 for t in times]
    return pts, (times if ok_t else None)


# ------------------------------------------------------------------ proveedores
class FixedGPS:
    """Proveedor sencillo que siempre devuelve las mismas coordenadas."""

    def __init__(self, lat=DEFAULT_LAT, lon=DEFAULT_LON, fuente="respaldo"):
        """Guarda la posición y etiqueta que devolverá cada consulta."""
        self.lat, self.lon, self.fuente = lat, lon, fuente

    def fix(self, t=None) -> Fix:
        """Devuelve la posición fija como una lectura válida."""
        return Fix(self.lat, self.lon, self.fuente, True)

    def close(self):
        """Implementa la interfaz común; no tiene recursos que cerrar."""
        pass


class RouteGPS:
    """Avanza sobre la polilínea a velocidad constante (o según los tiempos del archivo) y regresa (ida y vuelta)."""

    def __init__(self, points, speed_kmh=25.0, times=None, fuente="simulado", offset_s=0.0):
        """Precalcula distancias acumuladas para recorrer puntos por tiempo o velocidad."""
        self.pts, self.times, self.fuente, self.offset = points, times, fuente, offset_s
        self.speed = max(0.1, speed_kmh / 3.6)
        self.cum = [0.0]
        for a, b in zip(points, points[1:]):
            self.cum.append(self.cum[-1] + haversine_m(a[0], a[1], b[0], b[1]))
        self.total = self.cum[-1]
        self._t0 = time.time()

    def _at(self, d):
        """Interpola latitud y longitud en la ruta para una distancia acumulada en metros."""
        d = min(max(d, 0.0), self.total)
        i = min(max(bisect.bisect_right(self.cum, d) - 1, 0), len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        f = 0.0 if seg <= 0 else (d - self.cum[i]) / seg
        (la1, lo1), (la2, lo2) = self.pts[i], self.pts[i + 1]
        return la1 + f * (la2 - la1), lo1 + f * (lo2 - lo1)

    def fix(self, t=None) -> Fix:
        """Obtiene el punto correspondiente al tiempo y recorre la ruta de ida y vuelta."""
        if t is None:
            t = time.time() - self._t0
        t = t + self.offset
        if self.times:
            tt = min(max(t, 0.0), self.times[-1])
            j = min(max(bisect.bisect_right(self.times, tt) - 1, 0), len(self.pts) - 2)
            span = self.times[j + 1] - self.times[j]
            f = 0.0 if span <= 0 else (tt - self.times[j]) / span
            (la1, lo1), (la2, lo2) = self.pts[j], self.pts[j + 1]
            return Fix(la1 + f * (la2 - la1), lo1 + f * (lo2 - lo1), self.fuente, True)
        d = (self.speed * t) % (2 * self.total) if self.total > 0 else 0.0
        if d > self.total:
            d = 2 * self.total - d
        lat, lon = self._at(d)
        return Fix(lat, lon, self.fuente, True)

    def close(self):
        """Implementa la interfaz común; la ruta simulada no mantiene recursos externos."""
        pass


def _nmea_checksum_ok(line: str) -> bool:
    """Comprueba el checksum hexadecimal NMEA cuando la sentencia lo incluye."""
    if "*" not in line:
        return True
    body, _, chk = line.lstrip("$").partition("*")
    c = 0
    for ch in body:
        c ^= ord(ch)
    try:
        return c == int(chk.strip()[:2], 16)
    except ValueError:
        return False


def _nmea_deg(val: str, hemi: str, deg_digits: int):
    """Convierte grados y minutos NMEA a grados decimales con el hemisferio correcto."""
    if not val or not hemi:
        return None
    try:
        d = float(val[:deg_digits]) + float(val[deg_digits:]) / 60.0
    except ValueError:
        return None
    return -d if hemi in ("S", "W") else d


def parse_nmea(line: str):
    """Devuelve (lat, lon) de una sentencia GGA (calidad > 0) o RMC (estado A); None en otro caso."""
    line = line.strip()
    if not line.startswith("$") or not _nmea_checksum_ok(line):
        return None
    f = line.lstrip("$").split("*")[0].split(",")
    kind = f[0][-3:]
    try:
        if kind == "GGA" and len(f) > 6 and f[6] not in ("", "0"):
            lat, lon = _nmea_deg(f[2], f[3], 2), _nmea_deg(f[4], f[5], 3)
        elif kind == "RMC" and len(f) > 6 and f[2] == "A":
            lat, lon = _nmea_deg(f[3], f[4], 2), _nmea_deg(f[5], f[6], 3)
        else:
            return None
    except IndexError:
        return None
    return (lat, lon) if lat is not None and lon is not None else None


class SerialGPS:
    """Lee un módulo GPS USB (NMEA) en un hilo. fix().ok = False si no hay posición reciente."""

    def __init__(self, port, baud=9600, stale_s=3.0):
        """Abre el puerto serie e inicia un hilo que actualiza la última posición válida."""
        try:
            import serial  # pyserial
        except ImportError as e:
            raise RuntimeError("falta pyserial (pip install pyserial)") from e
        try:
            self.ser = serial.Serial(port, baud, timeout=1)
        except Exception as e:
            raise RuntimeError(f"no se pudo abrir {port}: {e}") from e
        self.stale_s, self._last, self._stop = stale_s, None, False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        """Lee sentencias NMEA hasta detenerse y guarda las coordenadas reconocidas."""
        while not self._stop:
            try:
                raw = self.ser.readline().decode("ascii", errors="ignore")
            except Exception:
                time.sleep(0.5)
                continue
            pos = parse_nmea(raw)
            if pos:
                self._last = (pos[0], pos[1], time.time())

    def fix(self, t=None) -> Fix:
        """Devuelve la última posición si no está vencida; de lo contrario indica fallo."""
        if self._last and time.time() - self._last[2] <= self.stale_s:
            return Fix(self._last[0], self._last[1], "gps", True)
        return Fix(None, None, "gps", False)

    def close(self):
        """Detiene el lector y cierra el puerto serie."""
        self._stop = True
        try:
            self.ser.close()
        except Exception:
            pass


class WindowsGPS:
    """Ubicación del propio Windows (servicio de ubicación: Wi-Fi/GPS integrado). Gratis y sin clave de API.
    Usa PowerShell + System.Device.Location. Precisión típica: decenas de metros (no sirve para saber en qué carril vas).
    Requiere: Configuración > Privacidad > Ubicación activada. `cmd` solo se usa en pruebas."""

    PS = ("Add-Type -AssemblyName System.Device; "
          "$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::High); "
          "$w.Start(); $ci=[Globalization.CultureInfo]::InvariantCulture; "
          "while($true){ Start-Sleep -Seconds 1; $l=$w.Position.Location; "
          "if(-not $l.IsUnknown){ [Console]::Out.WriteLine($l.Latitude.ToString($ci)+','+$l.Longitude.ToString($ci)); [Console]::Out.Flush() } }")

    def __init__(self, stale_s=5.0, cmd=None):
        """Inicia PowerShell para leer la ubicación de Windows en un proceso separado."""
        import subprocess
        cmd = cmd or ["powershell", "-NoProfile", "-NonInteractive", "-Command", self.PS]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception as e:
            raise RuntimeError(f"no se pudo iniciar PowerShell (¿no es Windows?): {e}") from e
        self.stale_s, self._last, self._stop = stale_s, None, False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        """Lee coordenadas del proceso, valida sus rangos y conserva la lectura más reciente."""
        for line in self.proc.stdout:
            if self._stop:
                break
            try:
                la, lo = line.strip().split(",")
                la, lo = float(la), float(lo)
            except ValueError:
                continue
            if -90 <= la <= 90 and -180 <= lo <= 180:
                self._last = (la, lo, time.time())

    def fix(self, t=None) -> Fix:
        """Devuelve la última coordenada de Windows si aún está dentro del plazo válido."""
        if self._last and time.time() - self._last[2] <= self.stale_s:
            return Fix(self._last[0], self._last[1], "windows", True)
        return Fix(None, None, "windows", False)

    def close(self):
        """Detiene el proceso de ubicación y libera sus recursos."""
        self._stop = True
        try:
            self.proc.kill()
        except Exception:
            pass


class GPSManager:
    """Consulta un proveedor principal y usa el proveedor de respaldo si no hay posición válida."""

    def __init__(self, primary, fallback):
        """Guarda los dos proveedores; el principal puede ser None si no pudo inicializarse."""
        self.primary, self.fallback = primary, fallback
        self.used_fallback = 0

    def fix(self, t=None) -> Fix:
        """Devuelve la lectura principal válida o incrementa el uso del proveedor de respaldo."""
        f = self.primary.fix(t) if self.primary is not None else Fix(None, None, "", False)
        if f.ok and f.lat is not None:
            return f
        self.used_fallback += 1
        return self.fallback.fix(t)

    def close(self):
        """Cierra ambos proveedores cuando implementan la operación de cierre."""
        for g in (self.primary, self.fallback):
            if g is not None:
                try:
                    g.close()
                except Exception:
                    pass


def build_gps(spec="sim", ruta=None, speed_kmh=25.0, fallback="fijo", lat=DEFAULT_LAT, lon=DEFAULT_LON, log=print):
    """Crea el GPSManager. Nunca lanza por falta de señal/archivo: avisa y usa el respaldo."""
    fixed = FixedGPS(lat, lon, "respaldo")

    def make(s, is_fallback=False):
        """Construye el proveedor indicado y aplica las opciones comunes de ubicación."""
        s = (s or "fijo").strip()
        low = s.lower()
        if low == "fijo":
            return FixedGPS(lat, lon, "respaldo")
        if low == "sim":
            pts, times = load_route(ruta)
            return RouteGPS(pts, speed_kmh, times=None, fuente="simulado")
        if low.startswith("archivo:"):
            pts, times = load_route(s.split(":", 1)[1])
            return RouteGPS(pts, speed_kmh, times=times, fuente="archivo")
        if low.startswith("serial:"):
            port, _, baud = s.split(":", 1)[1].partition("@")
            return SerialGPS(port, int(baud) if baud else 9600)
        if low == "windows":
            return WindowsGPS()
        raise ValueError(f"proveedor de GPS desconocido: {s} (usa sim | fijo | archivo:RUTA | serial:COM3 | windows)")

    try:
        primary = make(spec)
    except Exception as e:
        log(f"aviso: GPS '{spec}' no disponible ({type(e).__name__}: {e}). Se usan coordenadas de respaldo.")
        primary = None
    try:
        fb = make(fallback, True) if fallback else fixed
        if isinstance(fb, (SerialGPS, WindowsGPS)):
            fb = fixed
    except Exception as e:
        log(f"aviso: respaldo '{fallback}' no disponible ({e}). Se usan coordenadas fijas.")
        fb = fixed
    return GPSManager(primary, fb)
