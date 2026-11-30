# Comparación de arquitecturas

**Protocolo (idéntico para todos):** mismas particiones (`data/splits.csv`, sin fuga geográfica), semilla 42,
entrada 512×512, misma loss (CE ponderada con pesos recortados a 10 + Dice), AdamW lr 3e-4, hasta 30 épocas con
early stopping (paciencia 10) y selección del mejor checkpoint **por mIoU de daños en validación**. Test se evalúa una vez.

## Calidad
mIoU de daños = promedio de IoU de las 5 clases de daño (sin `background`).

| modelo | encoder | mIoU_dano_val | mIoU_dano_test | mIoU_todo_test | IoU_test_grieta_longitudinal | IoU_test_grieta_transversal | IoU_test_piel_cocodrilo | IoU_test_bache | IoU_test_reductor |
|---|---|---|---|---|---|---|---|---|---|
| unet | mobilenet_v2 | 0.637 | 0.592 | 0.653 | 0.43 | 0.51 | 0.7 | 0.52 | 0.81 |
| deeplabv3plus | mobilenet_v2 | 0.615 | 0.586 | 0.647 | 0.45 | 0.48 | 0.67 | 0.54 | 0.8 |
| deeplabv3plus_288x512 | mobilenet_v2 | 0.612 | 0.548 | 0.615 | 0.44 | 0.44 | 0.65 | 0.43 | 0.78 |

## Tamaño y latencia (batch 1, 512×512)
Hardware de medición: {"cpu": "x86_64", "cpu_count": 2, "torch_threads": 2, "gpu": "Tesla T4"}.
La latencia de CPU **cambia con la máquina**: se re-mide el `.onnx` en la laptop de la demo (Fase 4).

| modelo | params_M | MB_fp32 | MB_onnx | ms_pytorch_cpu | ms_onnx_cpu | fps_onnx_cpu | ms_gpu_fp32 | ms_gpu_fp16 |
|---|---|---|---|---|---|---|---|---|
| unet | 6.63 | 26.5 | 26.5 | 631.5 | 330.5 | 3.0 | 12.4 | 10.2 |
| deeplabv3plus | 4.38 | 17.5 | 17.5 | 279.2 | 229.6 | 4.4 | 9.3 | 8.4 |
| deeplabv3plus_288x512 | 4.38 | 17.5 | 17.5 | 160.5 | 83.4 | 12.0 | 8.1 | 8.5 |

## Recomendación automática (a validar por el equipo)
Entre los modelos con ≤ 100 ms en CPU (ONNX), `deeplabv3plus_288x512` tiene el mejor mIoU de daños en validación (0.612); no hay otro dentro de 0.01.

**Modelo sugerido: `deeplabv3plus_288x512`**
