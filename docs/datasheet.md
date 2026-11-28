# Datasheet — VialVision GDL

## IRD-Dataset (entrenamiento principal)
- Fuente: Zenodo, DOI 10.5281/zenodo.21370736 (licencia: ver `data/raw/ird/LICENSE.txt`)
- **Dominio real:** calles de Bagdad, Irak (no México). Fuentes: Dashcam, Drone, Mobile.
  Es una limitación de dominio conocida; se mide en Fase 3 con fotos de Guadalajara (OOD).
- Imágenes usadas: 1088 = 25% del dataset (submuestreo estratificado por fuente y has_mask, seed=42, por limitaciones de tiempo/cómputo; manifiesto oficial: 4,352; con máscara: 988;
  sin máscara = fondo puro: 100)
- Clases (6, ids de máscara): 0=background, 1=grieta_longitudinal, 2=grieta_transversal, 3=piel_cocodrilo, 4=bache, 5=reductor
- Anotaciones usadas: VOC `SegmentationClass`, convertidas a PNG indexado con `labelmap.txt`.

## Particiones (seed=42)
| source   |   test |   train |   val |
|:---------|-------:|--------:|------:|
| Dash     |     38 |     175 |    38 |
| Drone    |     82 |     377 |    82 |
| Mobile   |     45 |     206 |    45 |

**Anti-fuga:** las imágenes se agrupan por celda geográfica de ~200 m (GPS del manifiesto)
y cada grupo completo va a un solo split. Así, fotos casi idénticas de un mismo tramo
nunca están en train y test a la vez. Lista completa en `data/splits.csv`.
Test no se usa para elegir hiperparámetros.

## Distribución de clases (train)
| Clase | % píxeles | Imágenes que la contienen (todos los splits) | Peso sugerido en la loss |
|---|---|---|---|
| background | 87.93 % | 1088 | 1.559 |
| grieta_longitudinal | 0.30 % | 334 | 44.052 |
| grieta_transversal | 0.27 % | 272 | 44.488 |
| piel_cocodrilo | 8.41 % | 363 | 10.101 |
| bache | 1.31 % | 184 | 30.738 |
| reductor | 1.79 % | 108 | 26.893 |

Estrategia ante desbalance: pesos de clase `1/ln(1.02+freq)` (`docs/class_weights.json`),
augmentation, y reportar IoU por clase (nunca solo accuracy).

## Revisión manual de etiquetas
- Revisadas: 20  | mal: 0  | parciales: 8
- Tasa de error estimada: **20.0 %** (mal = 1, parcial = 0.5)
- Figura revisada: `docs/revision_etiquetas.png`

## CONCORNET2023 (solo prueba fuera de distribución, no entrena)
- Dataset mexicano (U. Michoacana), 790 imágenes, corrosión en concreto; formato YOLO bbox.
- Limitación: no tiene baches ni las mismas clases; sirve para robustez de textura.
