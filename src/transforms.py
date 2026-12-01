"""Transformaciones de entrenamiento y validación."""
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(height=512, width=None):
    """Redimensiona, aumenta y normaliza una muestra de entrenamiento.

    Si no se entrega ``width``, usa el mismo valor para alto y ancho.
    """
    width = width or height
    return A.Compose([
        A.Resize(height=height, width=width),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-5, 5), p=0.3),   # máscara usa interpolación NEAREST
        A.RandomBrightnessContrast(p=0.3),
        A.ColorJitter(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transform(height=512, width=None):
    """Redimensiona y normaliza validación/test sin aplicar aumentos aleatorios."""
    width = width or height
    return A.Compose([
        A.Resize(height=height, width=width),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
