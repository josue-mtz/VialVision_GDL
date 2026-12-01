#!/usr/bin/env python
"""
Pasa unas fotos por el modelo entrenado y guarda UNA figura (original | predicción).

  # tus propias fotos (archivos o una carpeta):
  python src/predict_samples.py --ckpt /content/drive/MyDrive/VialVision/checkpoints/unet/best.pth \
      --images foto1.jpg foto2.jpg foto3.jpg foto4.jpg foto5.jpg --out eval/unet_samples.png

  # o 5 imágenes de test del dataset:
  python src/predict_samples.py --ckpt .../best.pth --from-split test --proc /content/processed --n 5

El título de cada imagen muestra, por clase detectada: % de área y confianza media
(probabilidad media softmax de los píxeles que el modelo asignó a esa clase).
Esa "confianza" es la misma que usarás en la Fase 5 para el filtro >= 70 %.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.transforms import get_val_transform  # noqa: E402
from src.eda import COLORS, CLASSES, overlay  # noqa: E402

import segmentation_models_pytorch as smp  # noqa: E402

EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp"}   # .jfif es un JPEG normal


def collect(paths):
    """Expande rutas de entrada: acepta archivos y el contenido inmediato de carpetas."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT)
        else:
            out.append(p)
    return out


def load_model(ckpt_path, device):
    """Reconstruye la arquitectura indicada por el checkpoint y devuelve su tamaño de entrada."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = smp.create_model(ck["arch"], encoder_name=ck["encoder"], encoder_weights=None,
                             in_channels=3, classes=len(CLASSES))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["height"], ck["width"]


@torch.no_grad()
def predict(model, img, tf, device):
    """Predice clase y confianza por píxel para una imagen RGB ``uint8`` de forma H×W×3."""
    x = tf(image=img)["image"].unsqueeze(0).to(device)
    logits = model(x)
    logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
    conf, pred = logits.softmax(1)[0].max(0)
    return pred.cpu().numpy().astype(np.uint8), conf.cpu().numpy()


def main():
    """Carga el modelo, selecciona imágenes, genera comparaciones y guarda una figura."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--from-split", default=None, choices=[None, "train", "val", "test"])
    ap.add_argument("--proc", default=None)
    ap.add_argument("--n", type=int, default=None,
                    help="máx. de imágenes (por defecto: todas las de --images, o 5 con --from-split)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "samples.png"))
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, h, w = load_model(a.ckpt, device)
    tf = get_val_transform(h, w)

    files = collect(a.images)
    if a.from_split:
        allf = sorted(f for f in (Path(a.proc) / "images" / a.from_split).iterdir() if f.suffix.lower() in EXT)
        k = a.n or 5
        files += allf[:: max(1, len(allf) // k)][:k]
    files = files[: a.n] if a.n else files          # --n limita cuántas se muestran
    if not files:
        raise SystemExit("No hay imágenes. Usa --images o --from-split.")

    n = len(files)
    ncols = min(5, n)
    pares = -(-n // ncols)                       # filas de (original, predicción)
    fig, axes = plt.subplots(2 * pares, ncols, figsize=(4.2 * ncols, 7.2 * pares), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, f in enumerate(files):
        r, c_ = (i // ncols) * 2, i % ncols
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # respeta la rotación de fotos de celular
        im.thumbnail((1024, 1024))               # fotos 4K -> manejable para mostrar
        img = np.array(im)
        pred, conf = predict(model, img, tf, device)
        lines = []
        for c in range(1, len(CLASSES)):
            m = pred == c
            if m.any():
                lines.append(f"{CLASSES[c]}: {100 * m.mean():.1f}% área, conf {conf[m].mean():.2f}")
        axes[r, c_].imshow(img); axes[r, c_].set_title(Path(f).name[:28], fontsize=8)
        axes[r + 1, c_].imshow(overlay(img, pred))
        axes[r + 1, c_].set_title("\n".join(lines) or "sin daños detectados", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i] / 255) for i in range(1, len(CLASSES))]
    fig.legend(handles, CLASSES[1:], loc="lower center", ncol=5)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=110)
    print("✅ figura guardada en", a.out)


if __name__ == "__main__":
    main()
