# VialVision GDL

Sistema de visión por computadora para detección y georreferenciación de daños en la vía pública
(baches, grietas, reductores) en Guadalajara.

**Universidad de Guadalajara — Centro Universitario de Guadalajara** · Autor: Josué Uriel Martínez Ruíz

## Estado
| Fase | Contenido | Estado |
|---|---|---|
| 1 | Repo + datos + EDA + split sin fuga | `notebooks/00_fase1_colab.ipynb` |
| 2 | U-Net + métricas | `notebooks/02_modelo_unet_colab.ipynb` · tag `fase2` |
| 3 | DeepLabV3+ + ONNX + errores + OOD (modelo final: DeepLabV3+ a 288×512) | `notebooks/03_comparacion_colab.ipynb`, `docs/analisis_errores.md` · tag `fase3` |
| 4 | App en tiempo real (ONNX Runtime, CPU) | `app/run.py`, `docs/fase4_rendimiento.md` |
| 5 | GPS + dashboard + docs + tag | pendiente |

## Datos (Fase 1)
- Dataset: IRD-Dataset (Zenodo 10.5281/zenodo.21370736) — 4,352 imágenes, 6 clases. Ver `docs/datasheet.md`.
- Las imágenes no están en el repo. Pasos de descarga: `scripts/download_data.md`.
- Split sin fuga por celda geográfica de ~200 m: `data/splits.csv`.

## Reproducir Fase 1
1. Abrir `notebooks/00_fase1_colab.ipynb` en Colab (GPU no necesaria para esta fase).
2. Ejecutar las celdas 0–7 en orden.

## Demo en tiempo real (Fase 4)
Solo necesita Python 3.10+ (sin GPU, sin PyTorch):
```
pip install -r requirements-app.txt
python app/run.py --source mi_video.mp4        # video  (o --source 0 para cámara, o una carpeta de fotos)
```
Necesita `models/deeplabv3plus.onnx` (no se sube al repo; se exporta en el notebook 03 y queda en `VialVision/models` de Drive).
En pantalla: máscaras por clase, etiqueta con confianza, FPS y latencia en vivo. Teclas: `q` salir, `p` pausa, `+`/`-` umbral de
confianza, `m` máscaras, `a` ver también las de baja confianza, `s` captura. Mediciones y casos límite: `docs/fase4_rendimiento.md`.
Prueba automática de casos límite: `python scripts/probar_casos_limite.py`.
