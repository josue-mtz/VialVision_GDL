# VialVision GDL

Sistema de visión por computadora para detección y georreferenciación de daños en la vía pública
(baches, grietas, reductores) en Guadalajara.

**Universidad de Guadalajara — Centro Universitario de Guadalajara** · Autor: Josué Uriel Martínez Ruíz

## Estado
| Fase | Contenido | Estado |
|---|---|---|
| 1 | Repo + datos + EDA + split sin fuga | `notebooks/00_fase1_colab.ipynb` |
| 2 | U-Net + métricas | pendiente |
| 3 | DeepLabV3+ + ONNX + errores + OOD | pendiente |
| 4 | App en tiempo real | pendiente |
| 5 | GPS + dashboard + docs + tag | pendiente |

## Datos (Fase 1)
- Dataset: IRD-Dataset (Zenodo 10.5281/zenodo.21370736) — 4,352 imágenes, 6 clases. Ver `docs/datasheet.md`.
- Las imágenes no están en el repo. Pasos de descarga: `scripts/download_data.md`.
- Split sin fuga por celda geográfica de ~200 m: `data/splits.csv`.

## Reproducir Fase 1
1. Abrir `notebooks/00_fase1_colab.ipynb` en Colab (GPU no necesaria para esta fase).
2. Ejecutar las celdas 0–7 en orden.
