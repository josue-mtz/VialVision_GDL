"""Dataset de segmentación semántica para VialVision GDL."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

# Clases (índice = valor del píxel en la máscara)
CLASSES = [
    "background",
    "grieta_longitudinal",
    "grieta_transversal",
    "piel_cocodrilo",
    "bache",
    "reductor",
]
NUM_CLASSES = len(CLASSES)

# Etiquetas cortas para imprimir
SHORT = ["bg", "gl", "gt", "pc", "bache", "tope"]


class SegmentationDataset(Dataset):
    """
    Lee pares imagen/máscara de dos carpetas.
    Convención: mismo nombre de archivo, distinta extensión.
      images/xxx.jpg  <->  masks/xxx.png
    """

    def __init__(self, images_dir, masks_dir, transform=None):
        """Indexa pares imagen/máscara por nombre y prepara una transformación opcional."""
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform
        self.items = []
        for img_path in sorted(self.images_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            # busca la máscara con el mismo stem
            candidates = list(self.masks_dir.glob(img_path.stem + ".*"))
            if candidates:
                self.items.append((img_path, candidates[0]))
        if len(self.items) == 0:
            raise FileNotFoundError(
                f"No encontré pares en:\n  {images_dir}\n  {masks_dir}"
            )
        print(f"[SegmentationDataset] {len(self.items)} pares en {images_dir}")

    def __len__(self):
        """Devuelve cuántos pares de imagen y máscara se encontraron."""
        return len(self.items)

    def __getitem__(self, idx):
        """Carga un par, convierte la imagen a RGB y devuelve imagen y máscara como tensores."""
        img_path, mask_path = self.items[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        # Las máscaras en data/processed ya son PNG indexado (valor = id de clase 0..5),
        # generadas por src/prepare_data.py. No remapear aquí.

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask