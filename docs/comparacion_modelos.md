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

## Tamaño y latencia (batch 1, 512×512)
Hardware de medición: {"cpu": "x86_64", "cpu_count": 2, "torch_threads": 1, "gpu": "Tesla T4"}.
La latencia de CPU **cambia con la máquina**: se re-mide el `.onnx` en la laptop de la demo (Fase 4).

| modelo | params_M | MB_fp32 | MB_onnx | ms_pytorch_cpu | ms_onnx_cpu | fps_onnx_cpu | ms_gpu_fp32 | ms_gpu_fp16 |
|---|---|---|---|---|---|---|---|---|
| unet | 6.63 | 26.5 | 26.5 | 549.6 | 290.9 | 3.4 | 14.2 | 10.3 |
| deeplabv3plus | 4.38 | 17.5 | 17.5 | 323.6 | 156.5 | 6.4 | 9.1 | 7.9 |

## Recomendación automática (a validar por el equipo)
Ningún modelo cumple ≤ 100 ms en CPU con ONNX en esta máquina (medición de Colab).

_Sin sugerencia automática._
