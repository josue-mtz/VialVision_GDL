#!/usr/bin/env python
"""
Fase 3 — Análisis de errores y auditoría por subgrupos (dentro de distribución).

  python src/error_analysis.py --name unet --ckpt <...>/unet/best.pth --proc /content/processed --split test

Genera en eval/:
  errores_<name>_<split>.csv            IoU por imagen y clase, % de área GT/predicha, falsos positivos
  errores_<name>_<split>_peores.png     las 12 imágenes con daño real peor segmentadas   (GT | predicción)
  errores_<name>_<split>_falsos_pos.png las 8 imágenes SIN daño donde el modelo más "inventó" daño
  subgrupos_<name>_<split>.csv          IoU por fuente de captura (Dash / Drone / Mobile)
Con estas figuras eliges ≥5 errores, los agrupas por tipo (bache poco profundo, grieta fina, sombra, reflejo,
oclusión, tope borrado...) y escribes la hipótesis de causa en docs/analisis_errores.md.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import SegmentationDataset, CLASSES, NUM_CLASSES  # noqa: E402
from src.transforms import get_val_transform, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.eda import COLORS, overlay  # noqa: E402
from src.predict_samples import load_model  # noqa: E402


def denorm(x):
    """Revierte la normalización ImageNet para volver a mostrar una imagen legible."""
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((x.cpu() * s + m).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()


def ious_from_cm(cm):
    """Obtiene IoU y conteos real/predicho para cada clase de una matriz de confusión."""
    tp = np.diag(cm).astype(float)
    gt, pr = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gt + pr - tp > 0, tp / (gt + pr - tp), np.nan), gt, pr


def render(ds, model, device, stems, idx_of, out, titles):
    """Guarda una galería por imagen con entrada, máscara real y predicción."""
    n = len(stems)
    cols = 6
    rows = -(-n // 2)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    with torch.no_grad():
        for k, st in enumerate(stems):
            x, y = ds[idx_of[st]]
            pred = model(x[None].to(device)).argmax(1)[0].cpu().numpy()
            img = denorm(x)
            r, c = k // 2, (k % 2) * 3
            axes[r, c].imshow(img); axes[r, c].set_title(titles[k], fontsize=7)
            axes[r, c + 1].imshow(overlay(img, y.numpy())); axes[r, c + 1].set_title("real", fontsize=7)
            axes[r, c + 2].imshow(overlay(img, pred)); axes[r, c + 2].set_title("predicción", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i] / 255) for i in range(1, NUM_CLASSES)]
    fig.legend(handles, CLASSES[1:], loc="lower center", ncol=5, fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(out, dpi=100); plt.close()


def main():
    """Evalúa un split, calcula errores por imagen/fuente y guarda galerías de casos."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--proc", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--splits-csv", default=str(ROOT / "data" / "splits.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--k-worst", type=int, default=12)
    ap.add_argument("--k-fp", type=int, default=8)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, h, w = load_model(a.ckpt, device)
    proc, out = Path(a.proc), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = SegmentationDataset(proc / "images" / a.split, proc / "masks" / a.split, get_val_transform(h, w))
    idx_of = {p[0].stem: i for i, p in enumerate(ds.items)}
    sp = pd.read_csv(a.splits_csv)
    source_of = {Path(n).stem: s for n, s in zip(sp.image_name, sp.source)}

    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)
    rows, cm_src = [], defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))
    i0 = 0
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu()
            for k in range(len(x)):
                stem = ds.items[i0 + k][0].stem
                yk, pk = y[k].reshape(-1), pred[k].reshape(-1)
                cm = torch.bincount(yk * NUM_CLASSES + pk, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES).numpy()
                src = source_of.get(stem, "?")
                cm_src[src] += cm
                iou, gt, pr = ious_from_cm(cm)
                tot = cm.sum()
                row = {"imagen": stem, "fuente": src, "dano_gt": bool(gt[1:].sum() > 0)}
                for c in range(1, NUM_CLASSES):
                    row[f"iou_{CLASSES[c]}"] = iou[c] if gt[c] > 0 else np.nan
                    row[f"gt_pct_{CLASSES[c]}"] = 100 * gt[c] / tot
                    row[f"pred_pct_{CLASSES[c]}"] = 100 * pr[c] / tot
                dmg = [iou[c] for c in range(1, NUM_CLASSES) if gt[c] > 0]
                row["miou_img"] = float(np.mean(dmg)) if dmg else np.nan
                row["fp_pct"] = 100 * pr[1:].sum() / tot if gt[1:].sum() == 0 else np.nan
                rows.append(row)
            i0 += len(x)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"errores_{a.name}_{a.split}.csv", index=False)

    # ---- subgrupos por fuente de captura
    sg = []
    for src, cm in sorted(cm_src.items()):
        iou, gt, _ = ious_from_cm(cm)
        r = {"fuente": src, "imagenes": int((df.fuente == src).sum())}
        r.update({f"IoU_{CLASSES[c]}": round(float(iou[c]), 3) if gt[c] > 0 else np.nan for c in range(NUM_CLASSES)})
        r["mIoU_danos"] = round(float(np.nanmean(iou[1:])), 3)
        sg.append(r)
    sgdf = pd.DataFrame(sg)
    sgdf.to_csv(out / f"subgrupos_{a.name}_{a.split}.csv", index=False)
    print("\n=== Auditoría por fuente de captura ===")
    print(sgdf.to_string(index=False))

    # ---- galerías
    worst = df[df.dano_gt].nsmallest(a.k_worst, "miou_img")
    titles = [f"{r.imagen} | {r.fuente} | mIoU {r.miou_img:.2f}" for r in worst.itertuples()]
    render(ds, model, device, list(worst.imagen), idx_of, out / f"errores_{a.name}_{a.split}_peores.png", titles)
    fp = df[~df.dano_gt].dropna(subset=["fp_pct"]).nlargest(a.k_fp, "fp_pct")
    titles = [f"{r.imagen} | {r.fuente} | falso daño {r.fp_pct:.1f}% del área" for r in fp.itertuples()]
    if len(fp):
        render(ds, model, device, list(fp.imagen), idx_of, out / f"errores_{a.name}_{a.split}_falsos_pos.png", titles)

    print(f"\nImágenes con daño real: {int(df.dano_gt.sum())} | sin daño: {int((~df.dano_gt).sum())}")
    print(f"mIoU medio por imagen (solo con daño): {df.miou_img.mean():.3f}")
    print(f"Falso daño medio en imágenes sin daño: {df.fp_pct.mean():.2f} % del área")
    print("\nPeores casos:\n", worst[["imagen", "fuente", "miou_img"]].to_string(index=False))
    print(f"\n✅ Guardado en {out}")


if __name__ == "__main__":
    main()
