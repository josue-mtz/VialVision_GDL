"""Funciones de EDA para Fase 1 (se llaman desde notebooks/00_fase1_colab.ipynb)."""
import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib.pyplot as plt

CLASSES = ["background", "grieta_longitudinal", "grieta_transversal",
           "piel_cocodrilo", "bache", "reductor"]
COLORS = np.array([[0, 0, 0], [255, 0, 0], [255, 165, 0], [255, 255, 0],
                   [0, 120, 255], [180, 0, 255]], dtype=np.uint8)


def class_stats(proc: Path) -> pd.DataFrame:
    """Cuenta píxeles e imágenes por clase en train, val y test.

    Las máscaras procesadas deben usar IDs entre 0 y 5. Devuelve una fila por
    combinación de split y clase, con conteos y porcentaje de píxeles.
    """
    rows = []
    for split in ("train", "val", "test"):
        px = np.zeros(len(CLASSES), dtype=np.int64)
        imgs = np.zeros(len(CLASSES), dtype=np.int64)
        files = sorted((proc / "masks" / split).glob("*.png"))
        for f in files:
            m = np.array(Image.open(f))
            assert m.max() < len(CLASSES), f"id fuera de rango en {f.name}: {np.unique(m)}"
            c = np.bincount(m.ravel(), minlength=len(CLASSES))
            px += c
            imgs += (c > 0)
        for i, name in enumerate(CLASSES):
            rows.append(dict(split=split, clase=name, pixeles=int(px[i]),
                             pct_pixeles=100 * px[i] / max(px.sum(), 1),
                             imagenes=int(imgs[i]), n_split=len(files)))
    return pd.DataFrame(rows)


def plot_balance(stats: pd.DataFrame, out: Path):
    """Guarda y muestra gráficas del desbalance de píxeles y de imágenes por clase."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    tr = stats[stats.split == "train"]
    ax[0].bar(tr.clase, tr.pct_pixeles)
    ax[0].set_yscale("log"); ax[0].set_ylabel("% de píxeles (escala log)")
    ax[0].set_title("Desbalance de clases — train")
    ax[0].tick_params(axis="x", rotation=30)
    pv = stats.pivot(index="clase", columns="split", values="imagenes").loc[CLASSES]
    pv.plot.bar(ax=ax[1]); ax[1].set_title("Imágenes que contienen cada clase")
    ax[1].tick_params(axis="x", rotation=30)
    plt.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120); plt.show()


def class_weights(stats: pd.DataFrame, out: Path):
    """Calcula pesos ENet a partir de las frecuencias de train y los guarda como JSON.

    Devuelve un diccionario de pesos por clase para usar en la loss del modelo.
    """
    tr = stats[stats.split == "train"].set_index("clase").loc[CLASSES]
    freq = (tr.pixeles / tr.pixeles.sum()).values
    w = 1.0 / np.log(1.02 + freq)
    d = {c: round(float(x), 3) for c, x in zip(CLASSES, w)}
    Path(out).write_text(json.dumps(d, indent=2))
    return d


def overlay(img: np.ndarray, mask: np.ndarray, alpha=0.5):
    """Mezcla la máscara coloreada sobre la imagen sin modificar las entradas."""
    col = COLORS[np.clip(mask, 0, len(COLORS) - 1)]
    out = img.copy().astype(np.float32)
    m = mask > 0
    out[m] = (1 - alpha) * out[m] + alpha * col[m]
    return out.astype(np.uint8)


def review_sheet(proc: Path, out: Path, seed=1):
    """Crea una hoja de 20 imágenes con máscaras superpuestas para revisión manual.

    Selecciona hasta tres ejemplos por clase de daño y completa con ejemplos
    aleatorios. Devuelve los nombres de las imágenes incluidas.
    """
    rng = random.Random(seed)
    files = sorted((proc / "masks" / "train").glob("*.png"))
    has = {}
    for f in files:
        has[f.stem] = set(np.unique(np.array(Image.open(f))).tolist())
    picks = []
    for c in range(1, len(CLASSES)):
        pool = [s for s, k in has.items() if c in k and s not in picks]
        picks += rng.sample(pool, min(3, len(pool)))
    rest = [s for s in has if s not in picks]
    picks += rng.sample(rest, min(20 - len(picks), len(rest)))
    picks = picks[:20]

    fig, axes = plt.subplots(4, 5, figsize=(20, 13))
    for i, (ax, s) in enumerate(zip(axes.ravel(), picks), 1):
        ip = next((proc / "images" / "train").glob(s + ".*"))
        img = np.array(Image.open(ip).convert("RGB"))
        m = np.array(Image.open(proc / "masks" / "train" / (s + ".png")))
        if m.shape != img.shape[:2]:
            m = np.array(Image.fromarray(m).resize(img.shape[1::-1], Image.NEAREST))
        ax.imshow(overlay(img, m)); ax.axis("off")
        names = [CLASSES[k] for k in sorted(has[s]) if k > 0] or ["solo fondo"]
        ax.set_title(f"#{i} {s}\n{', '.join(names)}", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i] / 255) for i in range(1, 6)]
    fig.legend(handles, CLASSES[1:], loc="lower center", ncol=5)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=90); plt.show()
    return picks


def label_error_rate(veredictos: str):
    """Valida respuestas ``ok``, ``parcial`` o ``mal`` y estima el porcentaje de error.

    Cada respuesta parcial cuenta como medio error. Devuelve cantidad revisada,
    errores completos, parciales y porcentaje estimado.
    """
    v = [x.strip().lower() for x in veredictos.split() if x.strip()]
    bad = [x for x in v if x not in {"ok", "parcial", "mal"}]
    if bad:
        raise ValueError(f"Valores inválidos: {bad}. Usa solo ok / parcial / mal")
    mal, par = v.count("mal"), v.count("parcial")
    return len(v), mal, par, (100 * (mal + 0.5 * par) / len(v) if v else float("nan"))


def write_datasheet(path: Path, stats: pd.DataFrame, splits: pd.DataFrame, err, weights: dict):
    """Escribe un datasheet Markdown con particiones, clases, pesos y revisión manual.

    Usa los resultados calculados por las demás funciones de este módulo y
    devuelve también el texto escrito.
    """
    n, mal, par, pct = err
    ct = pd.crosstab(splits.source, splits.split)
    tr = stats[stats.split == "train"].set_index("clase")
    filas = "\n".join(f"| {c} | {tr.loc[c,'pct_pixeles']:.2f} % | "
                      f"{int(stats[(stats.clase==c)].imagenes.sum())} | {weights[c]} |"
                      for c in CLASSES)
    txt = f"""# Datasheet — VialVision GDL

## IRD-Dataset (entrenamiento principal)
- Fuente: Zenodo, DOI 10.5281/zenodo.21370736 (licencia: ver `data/raw/ird/LICENSE.txt`)
- **Dominio real:** calles de Bagdad, Irak (no México). Fuentes: Dashcam, Drone, Mobile.
  Es una limitación de dominio conocida; se mide en Fase 3 con fotos de Guadalajara (OOD).
- Imágenes usadas: {len(splits)} = {len(splits)/4352:.0%} del dataset (submuestreo estratificado por fuente y has_mask, seed=42, por limitaciones de tiempo/cómputo; manifiesto oficial: 4,352; con máscara: {int(splits.has_mask.sum())};
  sin máscara = fondo puro: {int((~splits.has_mask).sum())})
- Clases (6, ids de máscara): {', '.join(f'{i}={c}' for i, c in enumerate(CLASSES))}
- Anotaciones usadas: VOC `SegmentationClass`, convertidas a PNG indexado con `labelmap.txt`.

## Particiones (seed=42)
{ct.to_markdown()}

**Anti-fuga:** las imágenes se agrupan por celda geográfica de ~200 m (GPS del manifiesto)
y cada grupo completo va a un solo split. Así, fotos casi idénticas de un mismo tramo
nunca están en train y test a la vez. Lista completa en `data/splits.csv`.
Test no se usa para elegir hiperparámetros.

## Distribución de clases (train)
| Clase | % píxeles | Imágenes que la contienen (todos los splits) | Peso sugerido en la loss |
|---|---|---|---|
{filas}

Estrategia ante desbalance: pesos de clase `1/ln(1.02+freq)` (`docs/class_weights.json`),
augmentation, y reportar IoU por clase (nunca solo accuracy).

## Revisión manual de etiquetas
- Revisadas: {n}  | mal: {mal}  | parciales: {par}
- Tasa de error estimada: **{pct:.1f} %** (mal = 1, parcial = 0.5)
- Figura revisada: `docs/revision_etiquetas.png`

## CONCORNET2023 (solo prueba fuera de distribución, no entrena)
- Dataset mexicano (U. Michoacana), 790 imágenes, corrosión en concreto; formato YOLO bbox.
- Limitación: no tiene baches ni las mismas clases; sirve para robustez de textura.
"""
    Path(path).write_text(txt, encoding="utf-8")
    return txt
