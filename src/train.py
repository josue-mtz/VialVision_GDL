#!/usr/bin/env python
"""
Fase 2 — Entrenamiento de segmentación (U-Net + MobileNetV2 por defecto).

Uso típico (Colab):
  # prueba de humo: 2 épocas, 50 imágenes
  python src/train.py --proc /content/processed --name smoke --epochs 2 --subset 50 \
      --ckpt-dir /content/ckpt_smoke --out-dir /content/smoke_out

  # entrenamiento completo
  python src/train.py --proc /content/processed --name unet --epochs 30 \
      --ckpt-dir /content/drive/MyDrive/VialVision/checkpoints/unet

Fase 3 (comparación): mismo comando cambiando  --arch deeplabv3plus --name deeplabv3plus

Qué hace:
  * semillas fijas, AdamW + CosineAnnealing, AMP en GPU, early stopping
  * loss = CrossEntropy(pesos recortados a --wmax) + Dice
  * por época: loss train/val, mIoU, IoU por clase -> history.csv y checkpoint (last.pth / best.pth)
  * al final: evalúa best.pth en val y test -> <out-dir>/<name>_metrics.json (+ curvas y matriz de confusión)
  * reanudable: --resume continúa desde last.pth si Colab se desconecta
La selección del mejor checkpoint usa SOLO val (mIoU de las 5 clases de daño). Test se evalúa una vez al final.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import SegmentationDataset, CLASSES, NUM_CLASSES  # noqa: E402
from src.transforms import get_train_transform, get_val_transform  # noqa: E402

import segmentation_models_pytorch as smp  # noqa: E402


# ----------------------------------------------------------------- utilidades
def seed_everything(seed: int):
    """Fija semillas de Python, NumPy y PyTorch para hacer repetible el entrenamiento."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    """Da a cada trabajador del DataLoader una semilla derivada de PyTorch."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def clean(o):
    """Convierte arrays y escalares NumPy, rutas y NaN a valores serializables en JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, Path):
        return str(o)
    return o


def maybe_subset(ds, n, seed):
    """Devuelve todo el dataset o una muestra reproducible de hasta ``n`` elementos."""
    if not n or n >= len(ds):
        return ds
    idx = np.random.RandomState(seed).permutation(len(ds))[:n].tolist()
    return Subset(ds, idx)


def make_loader(ds, bs, shuffle, workers, seed):
    """Crea un DataLoader reproducible con ajustes adecuados para CPU/GPU."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle and len(ds) >= bs,   # BatchNorm no quiere batch de 1
                      worker_init_fn=worker_init, generator=g,
                      persistent_workers=workers > 0)


# ----------------------------------------------------------------- métricas
def metrics_from_cm(cm: np.ndarray) -> dict:
    """Calcula IoU, precisión, recall y exactitud a partir de una matriz real/predicho."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    return {
        "iou_per_class": {c: iou[i] for i, c in enumerate(CLASSES)},
        "precision_per_class": {c: prec[i] for i, c in enumerate(CLASSES)},
        "recall_per_class": {c: rec[i] for i, c in enumerate(CLASSES)},
        "miou_all": float(np.nanmean(iou)),
        "miou_damage": float(np.nanmean(iou[1:])),   # sin background: la métrica que importa
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "confusion_matrix": cm.astype(np.int64),
        "confusion_matrix_row_normalized": rown,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
    """Evalúa un modelo sin gradientes y acumula loss y matriz de confusión por píxel."""
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        pred = logits.argmax(1)
        k = y.reshape(-1) * NUM_CLASSES + pred.reshape(-1)
        cm += torch.bincount(k, minlength=NUM_CLASSES**2).view(NUM_CLASSES, NUM_CLASSES)
    m = metrics_from_cm(cm.cpu().numpy())
    m["loss"] = loss_sum / max(n, 1)
    return m


# ----------------------------------------------------------------- loss
class CEDice(nn.Module):
    """Suma CrossEntropy ponderada por clase y Dice para segmentación multiclase."""

    def __init__(self, weight):
        """Prepara ambas funciones de pérdida con los pesos de clase recibidos."""
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    def forward(self, logits, y):
        """Devuelve la suma de pérdidas para logits y máscaras reales de un lote."""
        return self.ce(logits, y) + self.dice(logits, y)


def load_class_weights(path: Path, wmax: float):
    """Lee pesos por clase, aplica el tope indicado o usa pesos unitarios si faltan."""
    if not Path(path).exists():
        print(f"[AVISO] no existe {path}; uso pesos = 1")
        return np.ones(NUM_CLASSES, dtype=np.float32)
    w = json.load(open(path))
    arr = np.array([w[c] for c in CLASSES], dtype=np.float32)
    return np.minimum(arr, wmax)


# ----------------------------------------------------------------- figuras
def plot_curves(hist, out):
    """Guarda gráficas de loss, mIoU y IoU por clase a lo largo de las épocas."""
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("Loss (CE ponderada + Dice)"); ax[0].set_xlabel("época"); ax[0].legend()
    ax[1].plot(ep, [h["val_miou_damage"] for h in hist], label="mIoU daños (sin fondo)")
    ax[1].plot(ep, [h["val_miou_all"] for h in hist], label="mIoU con fondo")
    ax[1].set_title("mIoU en validación"); ax[1].set_xlabel("época"); ax[1].legend()
    for c in CLASSES[1:]:
        ax[2].plot(ep, [h.get(f"val_iou_{c}", np.nan) for h in hist], label=c)
    ax[2].set_title("IoU por clase (val)"); ax[2].set_xlabel("época"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()


def plot_confusion(cm_norm, out, title):
    """Dibuja y guarda la matriz de confusión normalizada por clase real."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicho"); ax.set_ylabel("real"); ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    plt.colorbar(im); plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()


# ----------------------------------------------------------------- main
def main():
    """Configura datos/modelo, entrena con early stopping y evalúa el mejor checkpoint.

    Los argumentos controlan arquitectura, tamaño, optimización, carpetas de
    salida y reanudación; el checkpoint se selecciona con mIoU de daños en val.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", required=True, help="carpeta processed (images/ y masks/ con train,val,test)")
    ap.add_argument("--name", default="unet")
    ap.add_argument("--arch", default="unet", help="unet | deeplabv3plus | segformer ...")
    ap.add_argument("--encoder", default="mobilenet_v2")
    ap.add_argument("--weights", default="imagenet", help="imagenet | none")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--wmax", type=float, default=10.0, help="tope de los pesos de clase")
    ap.add_argument("--patience", type=int, default=10, help="early stopping (0 = desactivado)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0,
                    help="prueba de humo: usa N imágenes de train (y N/2 de val/test)")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--out-dir", default=str(ROOT / "eval"))
    ap.add_argument("--weights-json", default=str(ROOT / "docs" / "class_weights.json"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(f"Dispositivo: {device} | AMP: {amp}")
    if device.type == "cpu":
        print("[AVISO] sin GPU: en Colab activa Entorno de ejecución > GPU T4")

    proc = Path(a.proc)
    ckpt_dir, out_dir = Path(a.ckpt_dir), Path(a.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- datos
    tf_tr = get_train_transform(a.height, a.width)
    tf_va = get_val_transform(a.height, a.width)
    ds = {s: SegmentationDataset(proc / "images" / s, proc / "masks" / s,
                                 tf_tr if s == "train" else tf_va)
          for s in ("train", "val", "test")}
    half = max(8, a.subset // 2)
    ds["train"] = maybe_subset(ds["train"], a.subset, a.seed)
    ds["val"] = maybe_subset(ds["val"], half if a.subset else 0, a.seed)
    ds["test"] = maybe_subset(ds["test"], half if a.subset else 0, a.seed)
    dl = {s: make_loader(ds[s], a.batch_size, s == "train", a.workers, a.seed) for s in ds}
    print({s: len(ds[s]) for s in ds})

    # ---- modelo
    model = smp.create_model(a.arch, encoder_name=a.encoder,
                             encoder_weights=None if a.weights == "none" else a.weights,
                             in_channels=3, classes=NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.arch}+{a.encoder}: {n_params/1e6:.2f} M parámetros")

    w = load_class_weights(a.weights_json, a.wmax)
    print("pesos de clase (recortados):", dict(zip(CLASSES, np.round(w, 2).tolist())))
    criterion = CEDice(torch.tensor(w, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    # ---- reanudar
    hist, best, best_ep, start = [], -1.0, 0, 1
    last_p, best_p = ckpt_dir / "last.pth", ckpt_dir / "best.pth"
    if a.resume and last_p.exists():
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        hist, best, best_ep, start = ck["history"], ck["best"], ck["best_epoch"], ck["epoch"] + 1
        print(f"Reanudando desde la época {start} (mejor hasta ahora: {best:.4f} en época {best_ep})")

    meta = dict(arch=a.arch, encoder=a.encoder, height=a.height, width=a.width,
                classes=CLASSES, name=a.name)

    # ---- entrenamiento
    for ep in range(start, a.epochs + 1):
        t0 = time.time()
        model.train()
        tl, tn = 0.0, 0
        for x, y in dl["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * x.size(0)
            tn += x.size(0)
        sched.step()

        v = evaluate(model, dl["val"], criterion, device, amp)
        row = {"epoch": ep, "train_loss": tl / max(tn, 1), "val_loss": v["loss"],
               "val_miou_damage": v["miou_damage"], "val_miou_all": v["miou_all"],
               "lr": opt.param_groups[0]["lr"], "seg": round(time.time() - t0, 1)}
        row.update({f"val_iou_{c}": v["iou_per_class"][c] for c in CLASSES})
        hist.append(clean(row))

        score = float(np.nan_to_num(v["miou_damage"], nan=0.0))   # nan -> 0 para no romper la selección
        improved = score > best
        if improved:
            best, best_ep = score, ep
            torch.save({"model": model.state_dict(), **meta, "epoch": ep, "val_miou_damage": best}, best_p)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "history": hist,
                    "best": best, "best_epoch": best_ep, **meta}, last_p)
        pd.DataFrame(hist).to_csv(ckpt_dir / "history.csv", index=False)
        pd.DataFrame(hist).to_csv(out_dir / f"{a.name}_history.csv", index=False)

        ious = " ".join(f"{c[:6]}={np.nan_to_num(v['iou_per_class'][c]):.2f}" for c in CLASSES[1:])
        print(f"[{ep:02d}/{a.epochs}] train {row['train_loss']:.4f} | val {row['val_loss']:.4f} | "
              f"mIoU daños {v['miou_damage']:.3f} (todos {v['miou_all']:.3f}) | {ious} | "
              f"{row['seg']}s{'  ⭐ mejor' if improved else ''}")

        if a.patience and ep - best_ep >= a.patience:
            print(f"Early stopping: sin mejora en {a.patience} épocas (mejor: época {best_ep}).")
            break

    # ---- evaluación final con el MEJOR checkpoint
    ck = torch.load(best_p, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"\nEvaluación final con best.pth (época {ck['epoch']})")
    res = {s: evaluate(model, dl[s], criterion, device, amp) for s in ("val", "test")}
    for s in res:
        print(f"  {s}: mIoU daños {res[s]['miou_damage']:.3f} | mIoU todos {res[s]['miou_all']:.3f} | "
              f"IoU " + ", ".join(f"{c}={np.nan_to_num(res[s]['iou_per_class'][c]):.2f}" for c in CLASSES))

    out = {"name": a.name, "arch": a.arch, "encoder": a.encoder, "classes": CLASSES,
           "best_epoch": best_ep, "epochs_run": len(hist),
           "params_millions": n_params / 1e6, "size_mb_fp32": n_params * 4 / 1e6,
           "input_size_hw": [a.height, a.width],
           "n_images": {s: len(ds[s]) for s in ds},
           "note_metrics": "calculadas a la resolución de entrada de la red (máscaras reducidas con NEAREST)",
           "config": vars(a), "val": res["val"], "test": res["test"]}
    (out_dir / f"{a.name}_metrics.json").write_text(json.dumps(clean(out), indent=2, ensure_ascii=False))
    plot_curves(hist, out_dir / f"{a.name}_curves.png")
    plot_confusion(res["test"]["confusion_matrix_row_normalized"], out_dir / f"{a.name}_confusion_test.png",
                   f"Matriz de confusión por píxel — test ({a.name})")
    print(f"\n✅ Guardado en {out_dir}: {a.name}_metrics.json, _history.csv, _curves.png, _confusion_test.png")
    print(f"✅ Checkpoints en {ckpt_dir}: best.pth, last.pth")


if __name__ == "__main__":
    main()
