"""
Registro de detecciones válidas (Fase 5) en CSV, con filtro de confianza, persistencia y eliminación de duplicados.

Una detección se REGISTRA cuando una clase es válida (confianza media >= umbral Y área >= mínima, el mismo criterio
del análisis fuera de distribución) durante `persistencia` cuadros procesados seguidos (se toleran `tolerancia`
cuadros intermedios sin ella). Se registra un solo punto por evento: mientras la clase siga presente no se repite, y
termina el evento cuando falta `ausencia` cuadros seguidos. Además se descarta un punto si ya hay uno de la misma
clase a menos de `dedup_m` metros y `dedup_s` segundos.

Las clases en `revisar` (por defecto `reductor`, que en el análisis fuera de distribución marcó 4 de 5 alcantarillas
como tope) se guardan con revisar=1 para que una persona las confirme antes de actuar.

Columnas: id, timestamp, t_video_s, lat, lon, gps_fuente, clase, confianza, area_pct, revisar, cuadro, captura, modelo, fuente_video
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

from app.gps import haversine_m

FIELDS = ["id", "timestamp", "t_video_s", "lat", "lon", "gps_fuente", "clase", "confianza", "area_pct",
          "revisar", "cuadro", "captura", "modelo", "fuente_video"]


@dataclass
class _State:
    """Contadores y medidas recientes de una clase durante su evento de detección."""

    hits: int = 0
    misses: int = 0
    active: bool = False
    confs: list = field(default_factory=list)
    areas: list = field(default_factory=list)


class Registrador:
    """Convierte detecciones persistentes en registros CSV geolocalizados sin duplicados."""

    def __init__(self, csv_path, gps, persistencia=3, tolerancia=2, ausencia=5, dedup_m=15.0, dedup_s=20.0,
                 capturas=True, revisar=("reductor",), modelo="", fuente_video=""):
        """Configura filtros, GPS y CSV; crea el archivo o continúa sus identificadores."""
        self.path = Path(csv_path)
        self.gps = gps
        self.persist, self.tol, self.absent = max(1, persistencia), max(0, tolerancia), max(1, ausencia)
        self.dedup_m, self.dedup_s = dedup_m, dedup_s
        self.revisar = {r.strip() for r in revisar if r.strip()}
        self.modelo, self.fuente_video = modelo, fuente_video
        self.cap_dir = (self.path.parent / "capturas") if capturas else None
        self.state: dict[str, _State] = {}
        self.recent: list[tuple[str, float, float, float]] = []     # (clase, lat, lon, t)
        self.n_registros = 0
        self.n_duplicados = 0
        self.por_clase: dict[str, int] = {}
        self.last_fix = None
        self._next_id = 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                with open(self.path, newline="", encoding="utf-8") as f:
                    ids = [int(r["id"]) for r in csv.DictReader(f) if r.get("id", "").isdigit()]
                self._next_id = (max(ids) + 1) if ids else 1
            except Exception:
                self._next_id = 1
        else:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)

    def update(self, t, valid, annotated_bgr, frame_idx):
        """Llamar una vez por cuadro INFERIDO. `valid` = detecciones válidas del cuadro; t en segundos.
        Devuelve la lista de registros nuevos (dicts)."""
        new = []
        present = {d.name: d for d in valid}
        for name in set(self.state) | set(present):
            st = self.state.setdefault(name, _State())
            d = present.get(name)
            if d is not None:
                st.hits += 1
                st.misses = 0
                st.confs.append(d.conf)
                st.areas.append(d.area_pct)
                if len(st.confs) > 4 * self.persist:           # no crecer sin límite en eventos largos
                    del st.confs[:-self.persist], st.areas[:-self.persist]
                if not st.active and st.hits >= self.persist:
                    st.active = True
                    rec = self._registrar(name, st, t, annotated_bgr, frame_idx)
                    if rec:
                        new.append(rec)
            else:
                st.misses += 1
                if st.misses > self.tol and not st.active:
                    st.hits, st.confs, st.areas = 0, [], []
                if st.active and st.misses >= self.absent:
                    self.state[name] = _State()
        return new

    def _registrar(self, name, st, t, img, frame_idx):
        """Valida la ubicación, descarta duplicados y agrega el nuevo evento al CSV."""
        n = min(len(st.confs), self.persist)
        conf = sum(st.confs[-n:]) / n
        area = sum(st.areas[-n:]) / n
        fix = self.gps.fix(t)
        self.last_fix = fix
        if fix is None or not fix.ok or fix.lat is None:
            return None
        for cl, la, lo, tt in self.recent:
            if cl == name and (t - tt) < self.dedup_s and haversine_m(fix.lat, fix.lon, la, lo) < self.dedup_m:
                self.n_duplicados += 1
                return None
        self.recent.append((name, fix.lat, fix.lon, t))
        rid = self._next_id
        self._next_id += 1
        cap = ""
        if self.cap_dir is not None and img is not None:
            try:
                self.cap_dir.mkdir(parents=True, exist_ok=True)
                cap_path = self.cap_dir / f"{rid:05d}_{name}.jpg"
                if cv2.imwrite(str(cap_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                    cap = f"capturas/{cap_path.name}"
            except Exception:
                cap = ""
        rec = dict(id=rid, timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                   t_video_s=round(float(t), 2), lat=round(fix.lat, 6), lon=round(fix.lon, 6),
                   gps_fuente=fix.fuente, clase=name, confianza=round(conf, 3), area_pct=round(area, 2),
                   revisar=int(name in self.revisar), cuadro=int(frame_idx), captura=cap,
                   modelo=self.modelo, fuente_video=self.fuente_video)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(rec)
        self.n_registros += 1
        self.por_clase[name] = self.por_clase.get(name, 0) + 1
        return rec
