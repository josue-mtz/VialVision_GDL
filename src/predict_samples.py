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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.transforms import get_val_transform  # noqa: E402
from src.eda import COLORS, CLASSES, overlay  # noqa: E402

import segmentation_models_pytorch as smp  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT)
        else:
            out.append(p)
    return out


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = smp.create_model(ck["arch"], encoder_name=ck["encoder"], encoder_weights=None,
                             in_channels=3, classes=len(CLASSES))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["height"], ck["width"]


@torch.no_grad()
def predict(model, img, tf, device):
    """img: HxWx3 uint8. Devuelve (clase por píxel HxW, confianza por píxel HxW)."""
    x = tf(image=img)["image"].unsqueeze(0).to(device)
    logits = model(x)
    logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
    conf, pred = logits.softmax(1)[0].max(0)
    return pred.cpu().numpy().astype(np.uint8), conf.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--from-split", default=None, choices=[None, "train", "val", "test"])
    ap.add_argument("--proc", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "eval" / "samples.png"))
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, h, w = load_model(a.ckpt, device)
    tf = get_val_transform(h, w)

    files = collect(a.images)
    if a.from_split:
        allf = sorted(f for f in (Path(a.proc) / "images" / a.from_split).iterdir() if f.suffix.lower() in EXT)
        files += allf[:: max(1, len(allf) // a.n)][: a.n]
    if not files:
        raise SystemExit("No hay imágenes. Usa --images o --from-split.")

    n = len(files)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7.5), squeeze=False)
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        im.thumbnail((1024, 1024))               # fotos 4K -> manejable para mostrar
        img = np.array(im)
        pred, conf = predict(model, img, tf, device)
        lines = []
        for c in range(1, len(CLASSES)):
            m = pred == c
            if m.any():
                lines.append(f"{CLASSES[c]}: {100 * m.mean():.1f}% área, conf {conf[m].mean():.2f}")
        axes[0, i].imshow(img); axes[0, i].axis("off"); axes[0, i].set_title(Path(f).name[:28], fontsize=8)
        axes[1, i].imshow(overlay(img, pred)); axes[1, i].axis("off")
        axes[1, i].set_title("\n".join(lines) or "sin daños detectados", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i] / 255) for i in range(1, len(CLASSES))]
    fig.legend(handles, CLASSES[1:], loc="lower center", ncol=5)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=110)
    print("✅ figura guardada en", a.out)


if __name__ == "__main__":
    main()
