#!/usr/bin/env python
"""
Interpretabilidad del modelo final por SENSIBILIDAD A LA OCLUSIÓN (Avance A / Fase 5).

Idea: se tapa con un parche gris una ventana de la imagen, se vuelve a correr el modelo y se mide cuánta "confianza" pierde
la clase objetivo en la región que el modelo había marcado. Si tapar una zona hace caer mucho la confianza, esa zona
fue importante para la decisión. Es agnóstico al modelo (no usa gradientes), por eso corre con ONNX Runtime.

  python src/interpretabilidad.py --model models/deeplabv3plus_288x512.onnx --proc /content/processed --split test \
      [--extra fotos/img30.jpg fotos/img3.jpg] [--patch 48 --stride 24]

Elige automáticamente, de la partición, la imagen con más área real de cada clase de daño (+1 sin daño), y opcionalmente
imágenes extra (p. ej. fotos de Guadalajara con rejillas). Para cada una y cada clase detectada calcula el mapa de
importancia y la "concentración": fracción de la importancia que cae dentro de la región del daño (real si hay máscara, si no
la predicha) dividida por la fracción de área de esa región (>1 = el modelo mira el daño más de lo esperado por azar).

Salidas: docs/figuras/interpretabilidad_*.png · eval/interpretabilidad.csv · docs/interpretabilidad.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.detector import CLASSES, COLORS_BGR, Detector  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def softmax(l):
    """Convierte logits por clase en probabilidades normalizadas por píxel."""
    e = np.exp(l - l.max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)


def probs(det: Detector, bgr):
    """Preprocesa una imagen BGR y devuelve probabilidades ONNX con forma clase×alto×ancho."""
    x = det.preprocess(bgr)
    return softmax(det.session.run(None, {det.input_name: x})[0][0])          # (C,H,W)


def oclusion(det: Detector, bgr, cls, region, patch, stride):
    """Estima qué zonas apoyan una clase tapando parches y midiendo la caída de probabilidad.

    Devuelve el mapa de importancia y las probabilidades de la imagen sin ocluir.
    """
    small = cv2.resize(bgr, (det.w, det.h), interpolation=cv2.INTER_LINEAR)
    gris = np.full(3, small.reshape(-1, 3).mean(0), np.uint8)
    p0 = probs(det, small)
    s0 = float(p0[cls][region].sum())
    imp = np.zeros((det.h, det.w), np.float64)
    cnt = np.zeros((det.h, det.w), np.float64)
    ys = list(range(0, max(det.h - patch, 0) + 1, stride))
    xs = list(range(0, max(det.w - patch, 0) + 1, stride))
    if ys[-1] + patch < det.h:
        ys.append(det.h - patch)
    if xs[-1] + patch < det.w:
        xs.append(det.w - patch)
    for y in ys:
        for x in xs:
            oc = small.copy()
            oc[y:y + patch, x:x + patch] = gris
            s = float(probs(det, oc)[cls][region].sum())
            imp[y:y + patch, x:x + patch] += (s0 - s) / max(s0, 1e-9)
            cnt[y:y + patch, x:x + patch] += 1
    imp = imp / np.maximum(cnt, 1)
    return imp, p0


def elegir(proc: Path, split: str):
    """Elige la imagen con más píxeles reales por clase y, si existe, una sin daño."""
    imgs, masks = proc / "images" / split, proc / "masks" / split
    mejor, sin = {}, None
    for p in sorted(imgs.glob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        m = list(masks.glob(p.stem + ".*"))
        if not m:
            continue
        mk = cv2.imread(str(m[0]), cv2.IMREAD_UNCHANGED)
        if mk is None:
            continue
        if mk.ndim == 3:
            mk = mk[..., 0]
        cnt = np.bincount(mk.ravel(), minlength=len(CLASSES))
        if cnt[1:].sum() == 0:
            sin = sin or (p, m[0], "sin daño")
            continue
        for c in range(1, len(CLASSES)):
            if cnt[c] > mejor.get(c, (0,))[0]:
                mejor[c] = (cnt[c], p, m[0])
    out = [(v[1], v[2], f"real: {CLASSES[c]}") for c, v in sorted(mejor.items())]
    if sin:
        out.append(sin)
    return out


def figura(path, bgr, det, res_pred, mapas, titulo):
    """Guarda en una sola figura la imagen, la predicción y mapas de importancia."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    small = cv2.cvtColor(cv2.resize(bgr, (det.w, det.h)), cv2.COLOR_BGR2RGB)
    ov = small.copy()
    for c in range(1, len(CLASSES)):
        m = res_pred == c
        ov[m] = (0.5 * ov[m] + 0.5 * COLORS_BGR[c][::-1]).astype(np.uint8)
    n = 2 + len(mapas)
    fig, ax = plt.subplots(1, n, figsize=(4.2 * n, 2.9))
    ax = np.atleast_1d(ax)
    ax[0].imshow(small); ax[0].set_title("imagen", fontsize=9)
    ax[1].imshow(ov); ax[1].set_title("predicción del modelo", fontsize=9)
    for k, (c, imp, conc) in enumerate(mapas):
        v = max(float(np.abs(imp).max()), 1e-6)
        ax[2 + k].imshow(small)
        ax[2 + k].imshow(np.clip(imp, 0, None), cmap="jet", alpha=0.55, vmin=0, vmax=v)
        ax[2 + k].set_title(f"importancia: {CLASSES[c]}\nconcentración ×{conc:.1f}", fontsize=9)
    for x in ax:
        x.axis("off")
    fig.suptitle(titulo, fontsize=10)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=110)
    plt.close()


def main():
    """Selecciona imágenes, calcula explicaciones por oclusión y genera CSV, figuras e informe."""
    ap = argparse.ArgumentParser(description="Interpretabilidad por oclusión")
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    ap.add_argument("--proc", default=None, help="carpeta processed (images/<split>, masks/<split>)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--extra", nargs="*", default=[], help="imágenes extra sin máscara (p. ej. fotos de Guadalajara)")
    ap.add_argument("--patch", type=int, default=48)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--max-clases", type=int, default=2, help="clases de daño a explicar por imagen")
    ap.add_argument("--min-area", type=float, default=0.5, help="%% mínimo del área para explicar una clase")
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--docs-dir", default=str(ROOT / "docs"))
    a = ap.parse_args()

    det = Detector(a.model)
    name = Path(a.model).stem
    trabajo = []
    if a.proc:
        trabajo += elegir(Path(a.proc), a.split)
    trabajo += [(Path(p), None, "foto extra (sin máscara)") for p in a.extra if Path(p).is_file()]
    if not trabajo:
        sys.exit("No hay imágenes: usa --proc con images/<split> y masks/<split>, y/o --extra.")
    print(f"{len(trabajo)} imágenes | ventana {a.patch}px, paso {a.stride}px | modelo {name} ({det.w}x{det.h})")

    filas, figs = [], []
    for ip, mp, etiqueta in trabajo:
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  omito {ip.name}: ilegible")
            continue
        gt = None
        if mp is not None:
            mk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            mk = mk[..., 0] if mk.ndim == 3 else mk
            gt = cv2.resize(mk.astype(np.uint8), (det.w, det.h), interpolation=cv2.INTER_NEAREST)
        res = det.infer(bgr)
        total = res.pred.size
        cand = sorted([d for d in res.detections if d.area_pct >= a.min_area], key=lambda d: -d.area_pct)[: a.max_clases]
        mapas = []
        for d in cand:
            region = (res.pred == d.cls_id)
            imp, _ = oclusion(det, bgr, d.cls_id, region, a.patch, a.stride)
            pos = np.clip(imp, 0, None)
            tot = pos.sum()
            ref = (gt == d.cls_id) if (gt is not None and (gt == d.cls_id).any()) else region     # región de referencia
            ref_src = "real" if (gt is not None and (gt == d.cls_id).any()) else "predicha"
            frac_in = float(pos[ref].sum() / tot) if tot > 0 else float("nan")
            share = float(ref.sum() / total)
            conc = frac_in / share if share > 0 and frac_in == frac_in else float("nan")
            mapas.append((d.cls_id, imp, conc if conc == conc else 0.0))
            filas.append({"imagen": ip.name, "contexto": etiqueta, "clase_explicada": d.name, "confianza": round(d.conf, 3),
                          "area_pct": round(d.area_pct, 2), "region_referencia": ref_src,
                          "importancia_dentro_region": round(frac_in, 3), "area_region": round(share, 3),
                          "concentracion": round(conc, 2)})
            print(f"  {ip.name:28s} {d.name:20s} conf {d.conf:.2f} | importancia dentro de la región {frac_in:.2f} "
                  f"(área {share:.2f}) -> concentración x{conc:.1f}" if conc == conc else f"  {ip.name:28s} {d.name:20s} sin importancia medible")
        f = Path(a.docs_dir) / "figuras" / f"interpretabilidad_{len(figs) + 1:02d}_{ip.stem}.png"
        figura(f, bgr, det, res.pred, mapas, f"{ip.name} · {etiqueta}" + ("" if mapas else " · el modelo no marca daño"))
        figs.append((f, ip.name, etiqueta, bool(mapas)))

    df = pd.DataFrame(filas)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "interpretabilidad.csv", index=False)

    # ---- documento
    L = ["# Interpretabilidad — ¿en qué se fija el modelo?", "",
         "**Método: sensibilidad a la oclusión.** Se tapa con un parche gris de "
         f"{a.patch}×{a.patch} px (de la imagen reducida a {det.w}×{det.h}) cada ventana de la imagen, con paso de {a.stride} px, y se vuelve a "
         "correr el modelo final. La *importancia* de un píxel es cuánta de la confianza de la clase explicada (en la región que el modelo "
         "había marcado) se pierde cuando se tapa una ventana que lo contiene (promedio de las ventanas que lo cubren). No usa gradientes, así "
         "que sirve para el modelo exportado a ONNX que corre la app.", "",
         "**Cómo leer las figuras:** a la derecha de la predicción, el mapa de calor muestra la importancia (rojo = tapar esa zona "
         "baja mucho la confianza). La *concentración* compara la fracción de importancia que cae sobre la región del daño con la fracción de "
         "imagen que esa región ocupa: ×1 = el modelo mira tanto el daño como lo haría al azar; >×1 = se apoya más en el daño que en el "
         "contexto; <×1 = se apoya más en el contexto (carril, bordes, sombras).", "",
         "**Región de referencia:** la máscara real si la imagen tiene máscara; si no, la región predicha (en ese caso mide dónde "
         "mira para decidir, no si acierta).", ""]
    if len(df):
        t = df[["imagen", "contexto", "clase_explicada", "confianza", "region_referencia", "importancia_dentro_region", "area_region", "concentracion"]]
        L += ["## Resultados", "", "| Imagen | Contexto | Clase explicada | Confianza | Referencia | Importancia dentro de la región | Área de la región | Concentración |",
              "|---|---|---|---|---|---|---|---|"]
        for r in t.itertuples():
            nan = r.concentracion != r.concentracion
            L.append(f"| {r.imagen} | {r.contexto} | {r.clase_explicada} | {r.confianza:.2f} | {r.region_referencia} | "
                     f"{'—' if nan else format(r.importancia_dentro_region, '.2f')} | {r.area_region:.2f} | {'—' if nan else '×' + format(r.concentracion, '.1f')} |")
        ok = df.concentracion.dropna()
        L += ["", f"En **{int((ok > 1).sum())} de {len(ok)}** casos explicados la concentración fue mayor a ×1 (mediana ×{float(ok.median()):.1f})."
              if len(ok) else "", ""]
    L += ["## Figuras", ""]
    for f, nombre, etq, hubo in figs:
        L.append(f"![{nombre}](figuras/{f.name})")
        L.append(f"*{nombre} — {etq}*" + ("" if hubo else " (el modelo no marcó daño con área suficiente)"))
        L.append("")
    L += ["## Qué se puede y qué no se puede concluir",
          "- Es una explicación **local** (por imagen) y aproximada: depende del tamaño del parche y del color de relleno.",
          "- Muestra en qué zonas se apoya el modelo, **no** prueba que su razonamiento sea correcto: un modelo puede acertar mirando el contexto equivocado.",
          "- Se usan pocas imágenes (una por clase); sirve para auditar casos concretos, no para generalizar a toda la ciudad.",
          "- Úsese junto con `docs/analisis_errores.md` (errores típicos: rejillas confundidas con reductores, sombras, grietas finas)."]
    (Path(a.docs_dir) / "interpretabilidad.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nListo: docs/interpretabilidad.md · {len(figs)} figuras en {Path(a.docs_dir) / 'figuras'} · {out / 'interpretabilidad.csv'}")


if __name__ == "__main__":
    main()
