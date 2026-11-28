# Datasheet — VialVision GDL

## IRD-Dataset (principal)
- Fuente: Zenodo, DOI 10.5281/zenodo.21370736
- 4,352 imágenes RGB (dashcam / dron / móvil)
- Clases: grieta longitudinal, grieta transversal, piel de cocodrilo, bache, reductor
- Anotaciones: máscaras de segmentación (clase + objeto) y formato YOLO
- Licencia: ver Zenodo
- Particiones: train/val/test 70/15/15 **por video de origen** para evitar fuga

## CONCORNET2023 (validación)
- Dataset mexicano de concreto reforzado, 790 imágenes
- Uso: prueba fuera de distribución (no entrena)
- Limitación: no tiene clase "bache"

## Revisión manual de etiquetas
- Revisadas: 20
- Tasa de error estimada: __ %
- Notas: __