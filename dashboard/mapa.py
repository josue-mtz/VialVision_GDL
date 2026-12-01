#!/usr/bin/env python
"""
Dashboard austero (Fase 5): mapa con los daños registrados + resumen por tipo.

    python dashboard/mapa.py                                   # lee registros/detecciones.csv -> registros/mapa.html
    python dashboard/mapa.py --csv otro.csv --out mapa.html
    python dashboard/mapa.py --sin-internet                    # sin mapa base (la demo no depende de la red)

Genera: mapa.html (Folium, con capas por tipo, ventana emergente con captura y panel de resumen),
mapa_estatico.png (siempre, sin internet) y resumen_dashboard.json. Si Folium no está instalado
(pip install folium) igualmente deja el PNG y el resumen.
Los puntos con revisar=1 (por defecto `reductor`) se dibujan con borde punteado: requieren confirmación humana.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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


def panel_html(res: dict, sin_internet: bool) -> str:
    total = max(res["total"], 1)
    rows = ""
    for c, v in res["por_clase"].items():
        w = 100 * v["n"] / total
        rows += (f'<tr><td><span style="display:inline-block;width:11px;height:11px;background:{COLORS.get(c, "#666")};'
                 f'border-radius:50%;margin-right:6px"></span>{html.escape(c)}</td><td style="text-align:right">{v["n"]}</td>'
                 f'<td style="text-align:right">{(v["conf_media"] or 0) * 100:.0f}%</td></tr>'
                 f'<tr><td colspan="3"><div style="height:4px;background:#e5e5e5"><div style="height:4px;width:{w:.0f}%;'
                 f'background:{COLORS.get(c, "#666")}"></div></div></td></tr>')
    fuentes = ", ".join(f"{k}: {v}" for k, v in res["por_fuente_gps"].items()) or "—"
    aviso = ""
    if any(k != "gps" for k in res["por_fuente_gps"]):
        aviso = ('<div style="margin-top:6px;color:#8a4b00">Hay puntos con ubicación simulada o de respaldo: '
                 'no son posiciones reales de calle.</div>')
    if res["por_revisar"]:
        aviso += (f'<div style="margin-top:4px;color:#555">{res["por_revisar"]} punto(s) con borde punteado: '
                  f'requieren revisión humana.</div>')
    if sin_internet:
        aviso += '<div style="margin-top:4px;color:#555">Sin mapa base (modo sin internet).</div>'
    return (f'<div style="position:fixed;top:10px;right:10px;z-index:9999;background:#fff;padding:10px 12px;'
            f'border:1px solid #bbb;border-radius:6px;font:12px/1.35 Arial,sans-serif;min-width:230px;'
            f'box-shadow:0 1px 4px rgba(0,0,0,.25)"><b style="font-size:13px">VialVision GDL — daños registrados</b>'
            f'<div style="margin:4px 0">Total: <b>{res["total"]}</b></div>'
            f'<table style="width:100%;border-collapse:collapse"><tr style="color:#666"><td>Tipo</td>'
            f'<td style="text-align:right">N</td><td style="text-align:right">Conf. media</td></tr>{rows}</table>'
            f'<div style="margin-top:6px;color:#555">Ubicación: {html.escape(fuentes)}</div>{aviso}</div>')


def popup_html(r, csv_dir: Path, out_dir: Path) -> str:
    def g(k, default=""):
        v = r.get(k, default)
        return default if pd.isna(v) else v
    s = (f'<b>{html.escape(str(r["clase"]))}</b><br>confianza {float(g("confianza", 0)) * 100:.0f}% · '
         f'área {float(g("area_pct", 0)):.2f}%<br>{html.escape(str(g("timestamp")))}<br>'
         f'ubicación: {html.escape(str(g("gps_fuente")))} ({r["lat"]:.5f}, {r["lon"]:.5f})')
    if int(g("revisar", 0)):
        s += '<br><b style="color:#b45f00">Requiere revisión humana</b>'
    cap = str(g("captura"))
    if cap:
        p = csv_dir / cap
        if p.exists():
            rel = os.path.relpath(p, out_dir).replace("\\", "/")
            s += f'<br><img src="{html.escape(rel)}" width="240">'
    return s


def build_folium(df, res, out_html: Path, csv_dir: Path, sin_internet: bool):
    import folium
    if len(df):
        center = (float(df.lat.mean()), float(df.lon.mean()))
    else:
        center = CENTER
    m = folium.Map(location=center, zoom_start=16 if len(df) == 1 else 15,
                   tiles=None if sin_internet else "OpenStreetMap", control_scale=True)
    if sin_internet:
        m.get_root().header.add_child(folium.Element("<style>.leaflet-container{background:#f2f2f2}</style>"))
    groups = {}
    for c in sorted(df.clase.unique(), key=lambda k: CLASS_ORDER.index(k) if k in CLASS_ORDER else 99):
        groups[c] = folium.FeatureGroup(name=f"{c} ({int((df.clase == c).sum())})", show=True).add_to(m)
    for _, r in df.iterrows():
        col = COLORS.get(r["clase"], "#666666")
        rev = int(r["revisar"]) == 1
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])], radius=8, color="#222222" if not rev else col,
            weight=1.5 if not rev else 3, dash_array="4" if rev else None, fill=True, fill_color=col,
            fill_opacity=0.85 if not rev else 0.35,
            popup=folium.Popup(popup_html(r, csv_dir, out_html.parent), max_width=280),
            tooltip=f'{r["clase"]} {float(r.get("confianza", 0)) * 100:.0f}%',
        ).add_to(groups[r["clase"]])
    if len(df) > 1:
        la0, lo0, la1, lo1 = res["bbox"]
        if (la1 - la0) > 1e-5 or (lo1 - lo0) > 1e-5:
            m.fit_bounds([[la0, lo0], [la1, lo1]], padding=(40, 40))
    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(panel_html(res, sin_internet)))
    out_html.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_html))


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
        build_folium(df, res, out_html, csv_path.parent, a.sin_internet)
        print(f"Mapa interactivo: {out_html}  (ábrelo en el navegador)")
    except ImportError:
        print("aviso: falta Folium. Instálalo con `pip install folium` para el mapa interactivo (el PNG ya quedó).")
    except Exception as e:
        print(f"aviso: no se pudo crear el mapa interactivo ({type(e).__name__}: {e}). El PNG ya quedó.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
