#!/usr/bin/env python
"""
Fase 3 — Prueba fuera de distribución (fotos de calles de Guadalajara).

  python src/ood_eval.py --name unet --ckpt <...>/unet/best.pth --images <carpeta_fotos> \
      --labels docs/ood_etiquetas.csv

El dataset de entrenamiento es de Bagdad; esta prueba mide cuánto se degrada el modelo en tu ciudad.
Sin máscaras de referencia, la evaluación es A NIVEL DE IMAGEN y se reporta como tal:
  * alarma válida de una clase = área >= --min-area % de la imagen  Y  confianza media >= --conf
  * imágenes marcadas esperado=ninguno  -> falso positivo si hay alguna alarma válida
  * imágenes con daño esperado          -> acierto si alguna clase esperada da alarma válida
Etiquetas (docs/ood_etiquetas.csv, columnas imagen,esperado): `esperado` puede ser ninguno, bache, grieta,
piel_cocodrilo, reductor, o varias con '+'  (ej. bache+grieta). Filas vacías se ignoran.
Requisito de la rúbrica: al menos 50 imágenes (o un video) de Guadalajara.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.transforms import get_val_transform  # noqa: E402
from src.eda import CLASSES, overlay  # noqa: E402
from src.predict_samples import load_model, predict, collect  # noqa: E402

# >>> lógica pura (se prueba sin torch)
NONE_WORDS = {"ninguno", "ninguna", "sin_dano", "sin_daño", "nada", "no"}
ALIASES = {"grieta": ["grieta_longitudinal", "grieta_transversal"], "tope": ["reductor"], "bache": ["bache"]}


def parse_expected(txt):
    """'bache+grieta' -> {'bache','grieta_longitudinal','grieta_transversal'};  'ninguno' -> set();  vacío -> None"""
    if txt is None or (isinstance(txt, float) and np.isnan(txt)) or str(txt).strip() == "":
        return None
    out = set()
    for tok in str(txt).replace(",", "+").split("+"):
        t = tok.strip().lower()
        if not t or t in NONE_WORDS:
            continue
        out.update(ALIASES.get(t, [t]))
    return out


def summarize(df, labels):
    """df: una fila por imagen con columna 'validas' (lista de clases). labels: DataFrame(imagen, esperado)."""
    lab = {Path(str(i)).stem.lower(): parse_expected(e) for i, e in zip(labels.imagen, labels.esperado)}
    fp = n_none = hit = n_dmg = extras = 0
    detail = []
    for r in df.itertuples():
        exp = lab.get(Path(r.imagen).stem.lower())
        if exp is None:
            continue
        val = set(r.validas)
        if not exp:
            n_none += 1
            bad = bool(val)
            fp += bad
            detail.append((r.imagen, "ninguno", sorted(val), "FALSO POSITIVO" if bad else "ok"))
        else:
            n_dmg += 1
            ok = bool(exp & val)
            hit += ok
            extras += len(val - exp)
            detail.append((r.imagen, "+".join(sorted(exp)), sorted(val), "acierto" if ok else "NO DETECTADO"))
    return {"imagenes_sin_dano": n_none, "falsos_positivos": fp,
            "tasa_falsos_positivos": fp / n_none if n_none else None,
            "imagenes_con_dano": n_dmg, "aciertos": hit, "tasa_acierto": hit / n_dmg if n_dmg else None,
            "clases_extra_detectadas": extras, "detalle": detail}
# <<<


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="carpeta(s) o archivos")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--conf", type=float, default=0.70)
    ap.add_argument("--min-area", type=float, default=0.5, help="% mínimo del área de la imagen")
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, h, w = load_model(a.ckpt, device)
    tf = get_val_transform(h, w)
    files = collect(a.images)
    if not files:
        raise SystemExit("No encontré imágenes.")
    print(f"{len(files)} imágenes" + ("" if len(files) >= 50 else "  ⚠️ la rúbrica pide ≥ 50 de Guadalajara"))

    rows, sheets = [], []
    for f in files:
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((1024, 1024))
        img = np.array(im)
        pred, conf = predict(model, img, tf, device)
        r = {"imagen": Path(f).name}
        valid = []
        for c in range(1, len(CLASSES)):
            m = pred == c
            area = 100 * m.mean()
            cf = float(conf[m].mean()) if m.any() else np.nan
            r[f"area_{CLASSES[c]}"], r[f"conf_{CLASSES[c]}"] = round(area, 3), round(cf, 3) if m.any() else np.nan
            if area >= a.min_area and m.any() and cf >= a.conf:
                valid.append(CLASSES[c])
        r["validas"] = valid
        r["alarma"] = bool(valid)
        rows.append(r)
        sheets.append((Path(f).name, overlay(img, pred), valid))

    df = pd.DataFrame(rows)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    df.assign(validas=df.validas.apply(lambda v: "+".join(v))).to_csv(out / f"ood_{a.name}.csv", index=False)

    n = len(sheets); cols = min(6, n); rws = -(-n // cols)
    fig, axes = plt.subplots(rws, cols, figsize=(3.2 * cols, 2.7 * rws), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (nm, ov, val) in enumerate(sheets):
        ax = axes[i // cols, i % cols]; ax.imshow(ov)
        ax.set_title(f"{nm[:18]}\n{', '.join(val) if val else 'sin alarma'}", fontsize=6)
    plt.tight_layout(); plt.savefig(out / f"ood_{a.name}_hoja.png", dpi=100); plt.close()

    print(f"\nAlarmas válidas (área ≥ {a.min_area}% y conf ≥ {a.conf}): {int(df.alarma.sum())}/{n} imágenes")
    summ = {"n_imagenes": n, "umbral_conf": a.conf, "area_min_pct": a.min_area, "alarmas": int(df.alarma.sum())}
    if a.labels and Path(a.labels).exists():
        labels = pd.read_csv(a.labels)
        s = summarize(df, labels)
        summ.update(s)
        print(f"Falsos positivos: {s['falsos_positivos']}/{s['imagenes_sin_dano']} imágenes sin daño")
        print(f"Aciertos:         {s['aciertos']}/{s['imagenes_con_dano']} imágenes con daño")
        for d in s["detalle"]:
            print("  ", d)
    else:
        print("(sin --labels: solo se reportan alarmas por imagen)")
    (out / f"ood_{a.name}_resumen.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=str))
    print(f"\n✅ eval/ood_{a.name}.csv, ood_{a.name}_hoja.png, ood_{a.name}_resumen.json")


if __name__ == "__main__":
    main()
