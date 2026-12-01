#!/usr/bin/env python
"""
Dashboard austero (Fase 5): mapa con los daños registrados + resumen por tipo.

    python dashboard/mapa.py                                   # lee registros/detecciones.csv -> registros/mapa.html
    python dashboard/mapa.py --csv otro.csv --out mapa.html
    python dashboard/mapa.py --sin-internet                    # sin mapa base (la demo no depende de la red)

Genera: mapa.html (página autónoma, solo lectura: mapa, panel plegable, resumen, lista, quitar/restaurar y descarga de CSV),
mapa_estatico.png (siempre, sin internet) y resumen_dashboard.json. No necesita Folium.
Para rastrear en vivo (cámara + GPS del navegador) usa:  python dashboard/servidor.py
Los puntos con revisar=1 (por defecto `reductor`) se dibujan con borde punteado: requieren confirmación humana.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COLORS = {"grieta_longitudinal": "#ff0000", "grieta_transversal": "#ffa500", "piel_cocodrilo": "#e6c200",
          "bache": "#0078ff", "reductor": "#b400ff"}
CLASS_ORDER = list(COLORS)
CENTER = (20.6769, -103.3471)             # Centro de Guadalajara
NUMERIC = ["lat", "lon", "confianza", "area_pct", "revisar", "t_video_s"]


def load(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8")
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    need = {"lat", "lon", "clase"}
    if not need <= set(df.columns):
        raise ValueError(f"{csv_path}: faltan columnas {sorted(need - set(df.columns))}")
    df = df.dropna(subset=["lat", "lon"])
    df = df[(df.lat.between(-90, 90)) & (df.lon.between(-180, 180))]
    if "revisar" not in df.columns:
        df["revisar"] = 0
    df["revisar"] = df["revisar"].fillna(0).astype(int)
    return df.reset_index(drop=True)


def resumen(df: pd.DataFrame) -> dict:
    out = {"total": int(len(df)), "por_clase": {}, "por_revisar": int(df.revisar.sum()) if len(df) else 0,
           "por_fuente_gps": {}, "bbox": None, "primero": None, "ultimo": None}
    if len(df) == 0:
        return out
    for c in sorted(df.clase.unique(), key=lambda k: CLASS_ORDER.index(k) if k in CLASS_ORDER else 99):
        g = df[df.clase == c]
        out["por_clase"][c] = {"n": int(len(g)),
                               "conf_media": round(float(g.confianza.mean()), 3) if "confianza" in g else None,
                               "conf_min": round(float(g.confianza.min()), 3) if "confianza" in g else None,
                               "area_media_pct": round(float(g.area_pct.mean()), 2) if "area_pct" in g else None,
                               "por_revisar": int(g.revisar.sum())}
    if "gps_fuente" in df:
        out["por_fuente_gps"] = {k: int(v) for k, v in df.gps_fuente.value_counts().items()}
    out["bbox"] = [float(df.lat.min()), float(df.lon.min()), float(df.lat.max()), float(df.lon.max())]
    if "timestamp" in df:
        out["primero"], out["ultimo"] = str(df.timestamp.min()), str(df.timestamp.max())
    return out


def build_html(df, out_html: Path, csv_dir: Path, sin_internet: bool):
    """Página autónoma (sin Folium ni CDN): mapa propio + panel. Solo lectura: el rastreo en vivo requiere servidor.py."""
    rows = []
    for _, r in df.iterrows():
        d = {k: ("" if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
        cap = str(d.get("captura", "") or "")
        if cap and (csv_dir / cap).exists():
            d["captura"] = os.path.relpath(csv_dir / cap, out_html.parent).replace("\\", "/")
        elif cap:
            d["captura"] = ""
        rows.append(d)
    boot = json.dumps({"mode": "static", "rows": rows, "sinMapa": bool(sin_internet)}, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "web" / "index.html").read_text(encoding="utf-8").replace("/*VV_BOOT*/", "window.VV_BOOT=" + boot + ";")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    assets = HERE / "assets"
    if assets.is_dir():
        dst = out_html.parent / "assets"
        dst.mkdir(exist_ok=True)
        for f in assets.iterdir():
            if f.is_file() and f.suffix.lower() in (".png", ".ico", ".svg", ".jpg", ".jpeg", ".webp"):
                shutil.copy2(f, dst / f.name)


def static_png(df, res, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(df):
        for c, g in df.groupby("clase"):
            rev = g.revisar == 1
            col = COLORS.get(c, "#666")
            if (~rev).any():
                ax.scatter(g.lon[~rev], g.lat[~rev], s=80, c=col, edgecolors="#222", label=f"{c} ({int((~rev).sum())})", zorder=3)
            if rev.any():
                ax.scatter(g.lon[rev], g.lat[rev], s=80, facecolors="none", edgecolors=col, linewidths=2,
                           label=f"{c} por revisar ({int(rev.sum())})", zorder=3)
        ax.margins(0.12)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=8)
    ax.set_xlabel("longitud"); ax.set_ylabel("latitud"); ax.grid(alpha=.3)
    fuentes = ", ".join(f"{k}: {v}" for k, v in res["por_fuente_gps"].items())
    ax.set_title(f"VialVision GDL — {res['total']} daños registrados" + (f"\nubicación: {fuentes}" if fuentes else ""), fontsize=10)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Dashboard austero de VialVision GDL")
    ap.add_argument("--csv", default=str(ROOT / "registros" / "detecciones.csv"))
    ap.add_argument("--out", default=None, help="mapa HTML (por defecto, junto al CSV)")
    ap.add_argument("--png", default=None, help="mapa estático PNG (por defecto, junto al CSV)")
    ap.add_argument("--sin-internet", action="store_true", help="sin mapa base")
    ap.add_argument("--excluir", default="", help="ids a omitir, p. ej. 3,7 (no modifica el CSV)")
    a = ap.parse_args()
    csv_path = Path(a.csv)
    if not csv_path.is_file():
        print(f"ERROR: no existe {csv_path}. Corre primero la app con --registrar.")
        return 2
    try:
        df = load(csv_path)
    except Exception as e:
        print(f"ERROR: no se pudo leer {csv_path}: {e}")
        return 2
    if a.excluir.strip():
        try:
            ex = {int(x) for x in a.excluir.split(",") if x.strip()}
        except ValueError:
            print("ERROR: --excluir espera números separados por coma, p. ej. 3,7")
            return 2
        if "id" in df.columns:
            df = df[~df["id"].isin(ex)].reset_index(drop=True)
        print(f"Omitidos del mapa: {sorted(ex)}")
    res = resumen(df)
    out_html = Path(a.out) if a.out else csv_path.parent / "mapa.html"
    out_png = Path(a.png) if a.png else csv_path.parent / "mapa_estatico.png"
    print(f"Registros: {res['total']} | por clase: " + ", ".join(f"{k} {v['n']}" for k, v in res["por_clase"].items()))
    (csv_path.parent / "resumen_dashboard.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        static_png(df, res, out_png)
        print(f"Mapa estático (sin internet): {out_png}")
    except Exception as e:
        print(f"aviso: no se pudo crear el PNG ({e})")
    try:
        build_html(df, out_html, csv_path.parent, a.sin_internet)
        print(f"Mapa interactivo: {out_html}  (ábrelo en el navegador; para rastrear en vivo usa python dashboard/servidor.py)")
    except Exception as e:
        print(f"aviso: no se pudo crear el mapa interactivo ({type(e).__name__}: {e}). El PNG ya quedó.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
