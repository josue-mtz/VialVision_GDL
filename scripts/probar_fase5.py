#!/usr/bin/env python
"""
Pruebas automáticas de la Fase 5 (GPS, registro, dashboard, integración con la app).
    python scripts/probar_fase5.py            # todo (la integración necesita models/deeplabv3plus_288x512.onnx)
Imprime PASS/FAIL por prueba; código de salida 0 si todo pasa.
"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.gps import (FixedGPS, GPSManager, RouteGPS, build_gps, haversine_m, load_route, parse_nmea)  # noqa: E402
from app.registro import FIELDS, Registrador  # noqa: E402

RESULTS = []


def check(nombre, cond, detalle=""):
    """Acumula una aserción de la prueba y muestra su resultado."""
    RESULTS.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {nombre}" + (f"  ({detalle})" if (detalle and not cond) else ""))


def det(name, conf=0.85, area=2.0):
    """Construye una detección sencilla de prueba sin ejecutar el modelo."""
    return SimpleNamespace(name=name, conf=conf, area_pct=area, valid=True)


def nmea(body):
    """Añade al mensaje NMEA la suma de comprobación hexadecimal requerida."""
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}"


def pruebas_gps(tmp):
    """Comprueba proveedores GPS, parseo NMEA/GPX y selección de ubicación de respaldo."""
    pts, times = load_route(ROOT / "data" / "ruta_demo_gdl.csv")
    r = RouteGPS(pts, 25)
    check("ruta demo: >2 km y empieza en el Centro", r.total > 2000 and abs(r.fix(0).lat - pts[0][0]) < 1e-9)
    d = haversine_m(r.fix(10).lat, r.fix(10).lon, r.fix(0).lat, r.fix(0).lon)
    check("ruta simulada avanza a ~25 km/h (10 s ≈ 69 m)", 60 < d < 80, f"{d:.1f} m")
    t_back = 2 * r.total / r.speed
    check("ruta de ida y vuelta (sin saltos)", haversine_m(r.fix(t_back).lat, r.fix(t_back).lon, pts[0][0], pts[0][1]) < 1.0)
    gga = nmea("GPGGA,123519,2040.614,N,10320.826,W,1,08,0.9,1566.0,M,46.9,M,,")
    pos = parse_nmea(gga)
    check("NMEA GGA -> lat/lon de Guadalajara", pos and abs(pos[0] - 20.6769) < 1e-3 and abs(pos[1] + 103.3471) < 1e-3, str(pos))
    check("NMEA con checksum malo se ignora", parse_nmea(gga[:-2] + "00") is None)
    check("NMEA sin fix (calidad 0) se ignora", parse_nmea(nmea("GPGGA,123519,2040.614,N,10320.826,W,0,00,0.9,,,,,,")) is None)
    check("NMEA RMC válido", parse_nmea(nmea("GPRMC,123519,A,2040.614,N,10320.826,W,0.5,84.4,230394,,")) is not None)
    gpx = tmp / "r.gpx"
    gpx.write_text('<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
                   '<trkpt lat="20.67" lon="-103.35"><time>2026-01-01T10:00:00Z</time></trkpt>'
                   '<trkpt lat="20.68" lon="-103.34"><time>2026-01-01T10:00:10Z</time></trkpt></trkseg></trk></gpx>')
    p2, t2 = load_route(gpx)
    check("GPX con tiempos", len(p2) == 2 and t2 == [0.0, 10.0])
    rg = RouteGPS(p2, times=t2, fuente="archivo")
    f5 = rg.fix(5)
    check("GPX interpola por tiempo", abs(f5.lat - 20.675) < 1e-6 and f5.fuente == "archivo")
    m = GPSManager(FixedGPS(1, 1), FixedGPS(2, 2))
    check("GPSManager usa el primario si responde", m.fix().lat == 1)

    class Muerto:
        """Simula un GPS primario que falla para probar el proveedor de respaldo."""

        def fix(self, t=None):
            """Simula un GPS conectado que no tiene una posición válida."""
            from app.gps import Fix
            return Fix(None, None, "gps", False)
    m2 = GPSManager(Muerto(), FixedGPS(2, 2, "respaldo"))
    f = m2.fix()
    check("GPSManager cae a respaldo si el GPS no responde", f.lat == 2 and f.fuente == "respaldo" and m2.used_fallback == 1)
    avisos = []
    g = build_gps("serial:COM99", fallback="fijo", log=avisos.append)
    check("serial inexistente -> aviso y respaldo (sin excepción)", g.fix().ok and g.fix().fuente == "respaldo" and avisos)
    g = build_gps("archivo:/no/existe.gpx", fallback="fijo", log=avisos.append)
    check("archivo de ruta inexistente -> respaldo", g.fix().fuente == "respaldo")
    g = build_gps("raro", fallback="fijo", log=avisos.append)
    check("proveedor desconocido -> respaldo", g.fix().fuente == "respaldo")


def leer(path):
    """Lee un CSV de detecciones y devuelve sus filas como diccionarios."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pruebas_registro(tmp):
    """Verifica persistencia temporal, deduplicación, tolerancia y campos del CSV."""
    gps = RouteGPS(*load_route(ROOT / "data" / "ruta_demo_gdl.csv")[:1], speed_kmh=25)
    csvp = tmp / "r1" / "det.csv"
    reg = Registrador(csvp, gps, persistencia=3, tolerancia=1, ausencia=3, dedup_m=15, dedup_s=20, revisar=["reductor"])
    img = np.full((60, 80, 3), 90, np.uint8)
    t = 0.0

    def paso(dets):
        """Avanza el reloj simulado y entrega las detecciones al registrador."""
        nonlocal t
        t += 0.1
        return reg.update(t, dets, img, int(t * 10))
    n = len(paso([det("bache")]) + paso([det("bache")]))
    check("2 cuadros no bastan (persistencia 3)", n == 0)
    n = len(paso([det("bache")]))
    check("al 3er cuadro seguido se registra", n == 1 and reg.n_registros == 1)
    n = sum(len(paso([det("bache")])) for _ in range(10))
    check("mientras siga presente no se repite", n == 0 and reg.n_registros == 1)
    check("encabezado y campos del CSV", leer(csvp) and list(leer(csvp)[0].keys()) == FIELDS)
    row = leer(csvp)[0]
    check("fila: clase, confianza, gps_fuente, captura",
          row["clase"] == "bache" and abs(float(row["confianza"]) - 0.85) < 1e-6 and row["gps_fuente"] == "simulado"
          and row["captura"].startswith("capturas/") and (csvp.parent / row["captura"]).exists())
    for _ in range(4):
        paso([])
    for _ in range(3):
        paso([det("bache")])
    check("mismo bache (<15 m y <20 s) no se duplica", reg.n_registros == 1 and reg.n_duplicados == 1)
    t += 25.0                                   # 25 s después, ~170 m más adelante
    for _ in range(4):
        paso([])
    out = []
    for _ in range(3):
        out += paso([det("bache")])
    check("otro bache lejos y tiempo después sí se registra", reg.n_registros == 2 and len(out) == 1)
    out = []
    for _ in range(3):
        out += paso([det("reductor", 0.9, 1.5)])
    check("reductor se marca para revisión", out and out[0]["revisar"] == 1)
    # tolerancia: un cuadro perdido en medio no reinicia la racha
    reg2 = Registrador(tmp / "r2" / "d.csv", FixedGPS(), persistencia=3, tolerancia=1, capturas=False)
    reg2.update(0, [det("piel_cocodrilo")], img, 1)
    reg2.update(0.1, [], img, 2)
    reg2.update(0.2, [det("piel_cocodrilo")], img, 3)
    n = len(reg2.update(0.3, [det("piel_cocodrilo")], img, 4))
    check("tolerancia: 1 cuadro perdido no reinicia", n == 1)
    reg3 = Registrador(tmp / "r3" / "d.csv", FixedGPS(), persistencia=3, tolerancia=1, capturas=False)
    for k in range(6):
        reg3.update(k * 0.1, [det("bache")] if k % 3 == 0 else [], img, k)
    check("intermitente (1 de cada 3 cuadros) no registra", reg3.n_registros == 0)
    reg4 = Registrador(tmp / "r1" / "det.csv", FixedGPS(), persistencia=1, capturas=False)
    reg4.update(0, [det("bache")], img, 1)
    ids = [int(r["id"]) for r in leer(csvp)]
    check("al reabrir el CSV los id continúan", ids == sorted(set(ids)) and ids[-1] == max(ids) and len(ids) == len(set(ids)))


def video_prueba(path, n=45):
    """Video sintético: asfalto gris con líneas oscuras fijas (el modelo las lee como piel de cocodrilo con confianza alta)."""
    rng = np.random.default_rng(1)
    base = np.full((360, 640, 3), 120, np.uint8)
    for _ in range(60):
        cv2.line(base, (int(rng.integers(0, 640)), int(rng.integers(0, 360))),
                 (int(rng.integers(0, 640)), int(rng.integers(0, 360))), (30, 30, 30), 2)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 360))
    for i in range(n):
        f = base.copy()
        cv2.circle(f, (100 + i * 4, 300), 8, (200, 200, 200), -1)
        vw.write(f)
    vw.release()


def pruebas_integracion(tmp, model):
    """Ejecuta la app y el dashboard con video sintético y comprueba sus archivos de salida."""
    vid = tmp / "v.avi"
    video_prueba(vid)
    csvp = tmp / "int" / "det.csv"
    base = [sys.executable, str(ROOT / "app" / "run.py"), "--source", str(vid), "--model", model, "--no-display"]
    # umbrales por defecto (conf 0.70, área 0.5 %)
    p = subprocess.run(base + ["--registrar", "--registro", str(csvp), "--max-frames", "40"],
                       capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    check("app con --registrar termina bien", p.returncode == 0 and "Registro ACTIVO" in out and "Traceback" not in out, out[-300:])
    filas = leer(csvp) if csvp.exists() else []
    check("la app escribió 1 registro (piel_cocodrilo) con ubicación simulada, sin repetirlo cuadro a cuadro",
          len(filas) == 1 and filas[0]["clase"] == "piel_cocodrilo" and filas[0]["gps_fuente"] == "simulado"
          and filas[0]["lat"] and float(filas[0]["confianza"]) >= 0.70, f"{filas}")
    p = subprocess.run(base + ["--registrar", "--registro", str(tmp / "int4" / "d.csv"), "--conf", "0.99", "--max-frames", "30"],
                       capture_output=True, text=True, timeout=300)
    check("con umbral de confianza 0.99 no se registra nada (filtro activo)",
          p.returncode == 0 and not leer(tmp / "int4" / "d.csv"))
    p = subprocess.run(base + ["--registrar", "--registro", str(tmp / "int2" / "d.csv"), "--gps", "serial:COM99",
                               "--max-frames", "30"],
                       capture_output=True, text=True, timeout=300)
    filas2 = leer(tmp / "int2" / "d.csv") if (tmp / "int2" / "d.csv").exists() else []
    check("GPS no disponible: la app sigue y usa coordenadas de respaldo",
          p.returncode == 0 and "Traceback" not in (p.stdout + p.stderr) and all(r["gps_fuente"] == "respaldo" for r in filas2) and filas2,
          (p.stdout + p.stderr)[-300:])
    p = subprocess.run(base + ["--max-frames", "20", "--registro", str(tmp / "int3" / "d.csv")], capture_output=True, text=True, timeout=300)
    check("sin --registrar no se crea ningún CSV", p.returncode == 0 and not (tmp / "int3" / "d.csv").exists())
    # dashboard sobre esos registros
    p = subprocess.run([sys.executable, str(ROOT / "dashboard" / "mapa.py"), "--csv", str(csvp), "--sin-internet"],
                       capture_output=True, text=True, timeout=120)
    out = p.stdout + p.stderr
    check("dashboard: genera mapa.html y resumen",
          p.returncode == 0 and (csvp.parent / "mapa.html").exists() and (csvp.parent / "resumen_dashboard.json").exists()
          and "Traceback" not in out, out[-300:])
    p = subprocess.run([sys.executable, str(ROOT / "dashboard" / "mapa.py"), "--csv", str(tmp / "nada.csv")], capture_output=True, text=True)
    check("dashboard: CSV inexistente -> mensaje claro", p.returncode == 2 and "Traceback" not in (p.stdout + p.stderr))


def main():
    """Ejecuta pruebas unitarias de GPS/registro y, si existe el modelo, pruebas de integración."""
    tmp = Path(tempfile.mkdtemp(prefix="vialvision_f5_"))
    pruebas_gps(tmp)
    pruebas_registro(tmp)
    model = ROOT / "models" / "deeplabv3plus_288x512.onnx"
    if model.is_file():
        pruebas_integracion(tmp, str(model))
    else:
        print(f"[SKIP] integración: falta {model}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} pruebas OK  (archivos en {tmp})")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
