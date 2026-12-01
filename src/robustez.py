#!/usr/bin/env python
"""
Prueba de robustez del modelo final ante perturbaciones realistas de cámara (Fase 5).

Aplica a cada imagen de la partición (por defecto test) perturbaciones controladas —brillo, niebla, ruido, desenfoque
de movimiento, compresión JPEG, rotación— en dos severidades, corre el MISMO motor de la app (app/detector.py, ONNX
Runtime, preproceso idéntico al entrenamiento) y reporta cuánto cae el mIoU de daños frente a la imagen limpia.

  python src/robustez.py --model models/deeplabv3plus_288x512.onnx --proc /content/processed --split test

Salidas:  eval/robustez_<nombre>.csv · docs/figuras/robustez.png · docs/robustez_resultados.md
Solo necesita numpy, OpenCV, pandas, matplotlib y onnxruntime (sin PyTorch). La máscara real se reduce a la
resolución del modelo con vecino más cercano, igual que las métricas de entrenamiento.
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
from app.detector import CLASSES, Detector  # noqa: E402

NC = len(CLASSES)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ perturbaciones (BGR uint8 -> BGR uint8)
def brillo(img, f):
    """Oscurece o aclara la imagen multiplicando la intensidad de cada píxel."""
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def niebla(img, a):
    """Simula niebla mezclando la imagen con una capa gris según su intensidad."""
    gris = np.full_like(img, 200)
    return cv2.addWeighted(img, 1 - a, gris, a, 0)


def ruido(img, sigma):
    """Añade ruido gaussiano reproducible y mantiene los valores entre 0 y 255."""
    rng = np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def mov(img, k):
    """Simula desenfoque de movimiento horizontal con un kernel de longitud ``k``."""
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


def jpeg(img, q):
    """Comprime y vuelve a decodificar la imagen con la calidad JPEG indicada."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def rot(img, grados, interp=cv2.INTER_LINEAR, borde=cv2.BORDER_REFLECT):
    """Rota la imagen alrededor del centro sin cambiar sus dimensiones."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=interp, borderMode=borde)


# (familia, severidad, función de imagen, ¿también gira la máscara?)
CONDICIONES = [
    ("limpia", "-", lambda im: im, False),
    ("brillo bajo (noche/sombra)", "x0.5", lambda im: brillo(im, 0.5), False),
    ("brillo bajo (noche/sombra)", "x0.3", lambda im: brillo(im, 0.3), False),
    ("brillo alto (sol directo)", "x1.5", lambda im: brillo(im, 1.5), False),
    ("brillo alto (sol directo)", "x2.0", lambda im: brillo(im, 2.0), False),
    ("niebla / baja visibilidad", "30 %", lambda im: niebla(im, 0.3), False),
    ("niebla / baja visibilidad", "60 %", lambda im: niebla(im, 0.6), False),
    ("ruido gaussiano", "sigma 10", lambda im: ruido(im, 10), False),
    ("ruido gaussiano", "sigma 25", lambda im: ruido(im, 25), False),
    ("desenfoque de movimiento", "9 px", lambda im: mov(im, 9), False),
    ("desenfoque de movimiento", "21 px", lambda im: mov(im, 21), False),
    ("compresión JPEG", "calidad 30", lambda im: jpeg(im, 30), False),
    ("compresión JPEG", "calidad 10", lambda im: jpeg(im, 10), False),
    ("rotación de cámara", "5°", lambda im: rot(im, 5), True),
    ("rotación de cámara", "10°", lambda im: rot(im, 10), True),
]


def ious_from_cm(cm):
    """Calcula IoU por clase y conteos de píxeles reales/predichos desde la matriz."""
    tp = np.diag(cm).astype(float)
    gt, pr = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gt + pr - tp > 0, tp / (gt + pr - tp), np.nan), gt, pr


def pares(proc: Path, split: str):
    """Encuentra pares imagen/máscara del split y falla si no hay ninguno."""
    imgs, masks = proc / "images" / split, proc / "masks" / split
    out = []
    for p in sorted(imgs.glob("*")):
        if p.suffix.lower() in IMG_EXT:
            m = list(masks.glob(p.stem + ".*"))
            if m:
                out.append((p, m[0]))
    if not out:
        raise FileNotFoundError(f"No encontré pares imagen/máscara en {imgs} y {masks}")
    return out


def main():
    """Aplica perturbaciones al split elegido y genera métricas, gráfica e informe."""
    ap = argparse.ArgumentParser(description="Robustez ante perturbaciones")
    ap.add_argument("--model", default=str(ROOT / "models" / "deeplabv3plus_288x512.onnx"))
    ap.add_argument("--proc", required=True, help="carpeta processed (images/<split>, masks/<split>)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--max-images", type=int, default=0, help="usa solo las primeras N (prueba rápida)")
    ap.add_argument("--conf", type=float, default=0.70)
    ap.add_argument("--min-area", type=float, default=0.5)
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--docs-dir", default=str(ROOT / "docs"))
    a = ap.parse_args()

    det = Detector(a.model, conf=a.conf, min_area=a.min_area)
    name = Path(a.model).stem
    lista = pares(Path(a.proc), a.split)
    if a.max_images:
        lista = lista[: a.max_images]
    print(f"Modelo {name} ({det.w}x{det.h}) | {len(lista)} imágenes de '{a.split}' | {len(CONDICIONES)} condiciones")

    # carga una vez: imagen BGR y máscara
    datos = []
    for ip, mp in lista:
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if im is None or mk is None:
            print(f"  aviso: omito {ip.name} (ilegible)")
            continue
        if mk.ndim == 3:
            mk = mk[..., 0]
        datos.append((im, mk.astype(np.uint8)))
    n_sin_dano = sum(1 for _, mk in datos if not (mk > 0).any())

    filas = []
    for fam, sev, fn, gira_mask in CONDICIONES:
        cm = np.zeros((NC, NC), np.int64)
        falsas = 0
        for im, mk in datos:
            x = fn(im)
            m = rot(mk, float(sev.rstrip("°")), cv2.INTER_NEAREST, cv2.BORDER_CONSTANT) if gira_mask else mk
            res = det.infer(x)
            gt = cv2.resize(m, (det.w, det.h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
            gt = np.clip(gt, 0, NC - 1)
            cm += np.bincount((gt * NC + res.pred.astype(np.int64)).ravel(), minlength=NC * NC).reshape(NC, NC)
            if not (m > 0).any() and res.valid:
                falsas += 1
        iou, g, _ = ious_from_cm(cm)
        fila = {"condicion": fam, "severidad": sev, "mIoU_danos": round(float(np.nanmean(iou[1:])), 3)}
        for c in range(1, NC):
            fila[f"IoU_{CLASSES[c]}"] = round(float(iou[c]), 3) if g[c] > 0 else np.nan
        fila["falsas_alarmas_sin_dano"] = f"{falsas}/{n_sin_dano}"
        filas.append(fila)
        print(f"  {fam:30s} {sev:11s} mIoU daños {fila['mIoU_danos']:.3f}  falsas alarmas {fila['falsas_alarmas_sin_dano']}")

    df = pd.DataFrame(filas)
    base = float(df.loc[0, "mIoU_danos"])
    df.insert(3, "cambio_vs_limpia", (df["mIoU_danos"] - base).round(3))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"robustez_{name}.csv", index=False)

    # figura
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.iloc[1:]
    et = [f"{r.condicion}\n{r.severidad}" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    cols = ["#12b76a" if v >= -0.05 else "#f59e0b" if v >= -0.15 else "#e5484d" for v in d.cambio_vs_limpia]
    ax.bar(range(len(d)), d.mIoU_danos, color=cols)
    ax.axhline(base, color="#1d6bff", ls="--", lw=1.5, label=f"imagen limpia ({base:.3f})")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(et, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("mIoU de daños")
    ax.set_title(f"Robustez de {name} ante perturbaciones ({len(datos)} imágenes de {a.split})")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    fig_dir = Path(a.docs_dir) / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "robustez.png", dpi=130)
    plt.close()

    # tabla en markdown (se enlaza desde docs/robustez_y_despliegue.md)
    peor = d.loc[d.cambio_vs_limpia.idxmin()]
    md = [f"# Resultados de robustez — {name}", "",
          f"Partición `{a.split}` ({len(datos)} imágenes, {n_sin_dano} sin daño). Motor: `app/detector.py` (ONNX Runtime). "
          f"Criterio de falsa alarma: una clase válida (confianza ≥ {a.conf:.2f} y área ≥ {a.min_area} %) en una imagen sin daño real.", "",
          "| Perturbación | Severidad | mIoU de daños | Cambio vs. limpia | Falsas alarmas (imágenes sin daño) |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.condicion} | {r.severidad} | {r.mIoU_danos:.3f} | {r.cambio_vs_limpia:+.3f} | {r.falsas_alarmas_sin_dano} |")
    md += ["", f"**Caso más dañino:** {peor.condicion} ({peor.severidad}), {peor.cambio_vs_limpia:+.3f} de mIoU.", "",
           "Figura: `docs/figuras/robustez.png`. CSV: `eval/robustez_" + name + ".csv`.",
           "Nota: la rotación gira también la máscara real (el borde queda como fondo); el resto no altera la máscara."]
    (Path(a.docs_dir) / "robustez_resultados.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nListo: {out / ('robustez_' + name + '.csv')} · {fig_dir / 'robustez.png'} · {Path(a.docs_dir) / 'robustez_resultados.md'}")


if __name__ == "__main__":
    main()
