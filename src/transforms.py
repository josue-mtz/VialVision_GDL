"""Transformaciones de entrenamiento y validación."""
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(height=512, width=None):
    """get_train_transform(512) -> 512x512 ; get_train_transform(288, 512) -> alto 288, ancho 512."""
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
    width = width or height
    return A.Compose([
        A.Resize(height=height, width=width),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
