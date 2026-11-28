"""
Convierte IRD-Dataset (formato VOC) a la estructura estándar:

  data/processed/
  ├── images/{train,val,test}/
  └── masks/{train,val,test}/

Corre DESDE COLAB (los datos viven en Drive).

Uso típico:
  !python src/prepare_data.py \
      --images /content/drive/MyDrive/ird_dataset/images \
      --masks  /content/drive/MyDrive/ird_dataset/masks/SegmentationClass \
      --dst    /content/drive/MyDrive/VialVision/data/processed \
      --val 0.15 --test 0.15 --seed 42
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_pairs(images_dir: Path, masks_dir: Path, include_bg: bool):
    """
    Empareja imagen ↔ máscara por 'stem' case-insensitive.
    Si include_bg=True, imágenes sin máscara se incluyen como fondo total.
    """
    images = [p for p in sorted(images_dir.iterdir())
              if p.suffix.lower() in VALID_EXT]
    # ⬇️ clave: índice en minúsculas
    mask_index = {p.stem.lower(): p for p in masks_dir.iterdir()
                  if p.suffix.lower() in VALID_EXT}

    pairs, missing = [], []
    for img in images:
        key = img.stem.lower()
        if key in mask_index:
            pairs.append((img, mask_index[key]))
        else:
            missing.append(img)
            if include_bg:
                pairs.append((img, None))

    print(f"Imágenes totales:      {len(images)}")
    print(f"Con máscara:           {len(pairs) - len(missing)}")
    print(f"Sin máscara (bg):      {len(missing)}  "
          f"{'(incluidas)' if include_bg else '(excluidas)'}")
    if missing:
        print(f"  Ejemplos sin máscara: {[m.name for m in missing[:3]]}")
    return pairs


def split_by_source(pairs, val_ratio, test_ratio, seed):
    """
    Agrupa por prefijo (normalizado a minúsculas) y corta secuencialmente.
    """
    groups = defaultdict(list)
    for img, mask in pairs:
        source = img.stem.split("_")[0].lower()  # ⬅️ normalizar
        groups[source].append((img, mask))

    train, val, test = [], [], []
    rng = random.Random(seed)
    print(f"\nFuentes detectadas: {sorted(groups.keys())}")
    for source in sorted(groups.keys()):
        items = sorted(groups[source], key=lambda x: x[0].name)
        n = len(items)
        n_val = max(1, int(n * val_ratio))
        n_test = max(1, int(n * test_ratio))
        test_s = items[:n_test]
        val_s = items[n_test:n_test + n_val]
        train_s = items[n_test + n_val:]
        rng.shuffle(train_s); rng.shuffle(val_s); rng.shuffle(test_s)
        train += train_s; val += val_s; test += test_s
        print(f"  {source:8s}: total={n:4d}  train={len(train_s):4d}  "
              f"val={len(val_s):3d}  test={len(test_s):3d}")
    return train, val, test


def write_split(pairs, split, dst: Path, bg_png_shape=None):
    img_dir = dst / "images" / split
    mask_dir = dst / "masks" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    import numpy as np

    for img, mask in pairs:
        shutil.copy2(img, img_dir / img.name)
        target_mask = mask_dir / (img.stem + ".png")
        if mask is None:
            # máscara de fondo total (todo ceros)
            arr = np.zeros(bg_png_shape or (512, 512), dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(target_mask)
        else:
            shutil.copy2(mask, target_mask)
    print(f"  {split}: {len(pairs)} pares → {img_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-background", action="store_true",
                    help="Si lo pasas, descarta imágenes sin máscara.")
    args = ap.parse_args()

    images_dir = Path(args.images)
    masks_dir = Path(args.masks)
    dst = Path(args.dst)

    include_bg = not args.exclude_background
    pairs = collect_pairs(images_dir, masks_dir, include_bg=include_bg)
    if not pairs:
        raise SystemExit("Sin pares válidos. Revisa rutas y nombres.")

    train, val, test = split_by_source(pairs, args.val, args.test, args.seed)
    print(f"\nTOTAL: train={len(train)}  val={len(val)}  test={len(test)}")

    # Tamaño por defecto para máscaras de fondo (ajústalo si cambias el resize)
    bg_shape = (512, 512)
    write_split(train, "train", dst, bg_png_shape=bg_shape)
    write_split(val, "val", dst, bg_png_shape=bg_shape)
    write_split(test, "test", dst, bg_png_shape=bg_shape)
    print(f"\n✅ Listo en: {dst}")


if __name__ == "__main__":
    main()