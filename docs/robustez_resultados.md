# Resultados de robustez — deeplabv3plus_288x512

Partición `test` (165 imágenes, 10 sin daño). Motor: `app/detector.py` (ONNX Runtime). Criterio de falsa alarma: una clase válida (confianza ≥ 0.70 y área ≥ 0.5 %) en una imagen sin daño real.

| Perturbación | Severidad | mIoU de daños | Cambio vs. limpia | Falsas alarmas (imágenes sin daño) |
|---|---|---|---|---|
| limpia | - | 0.548 | +0.000 | 0/10 |
| brillo bajo (noche/sombra) | x0.5 | 0.539 | -0.009 | 0/10 |
| brillo bajo (noche/sombra) | x0.3 | 0.459 | -0.089 | 0/10 |
| brillo alto (sol directo) | x1.5 | 0.543 | -0.005 | 0/10 |
| brillo alto (sol directo) | x2.0 | 0.505 | -0.043 | 0/10 |
| niebla / baja visibilidad | 30 % | 0.543 | -0.005 | 0/10 |
| niebla / baja visibilidad | 60 % | 0.435 | -0.113 | 0/10 |
| ruido gaussiano | sigma 10 | 0.528 | -0.020 | 0/10 |
| ruido gaussiano | sigma 25 | 0.471 | -0.077 | 0/10 |
| desenfoque de movimiento | 9 px | 0.542 | -0.006 | 0/10 |
| desenfoque de movimiento | 21 px | 0.303 | -0.245 | 0/10 |
| compresión JPEG | calidad 30 | 0.533 | -0.015 | 0/10 |
| compresión JPEG | calidad 10 | 0.441 | -0.107 | 0/10 |
| rotación de cámara | 5° | 0.554 | +0.006 | 0/10 |
| rotación de cámara | 10° | 0.542 | -0.006 | 0/10 |

**Caso más dañino:** desenfoque de movimiento (21 px), -0.245 de mIoU.

Figura: `docs/figuras/robustez.png`. CSV: `eval/robustez_deeplabv3plus_288x512.csv`.
Nota: la rotación gira también la máscara real (el borde queda como fondo); el resto no altera la máscara.
