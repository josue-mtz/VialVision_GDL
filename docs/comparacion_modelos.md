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
Hardware de medición: {"cpu": "x86_64", "cpu_count": 2, "torch_threads": 2, "gpu": "Tesla T4"}.
La latencia de CPU **cambia con la máquina**: se re-mide el `.onnx` en la laptop de la demo (Fase 4).

| modelo | params_M | MB_fp32 | MB_onnx | ms_pytorch_cpu | ms_onnx_cpu | fps_onnx_cpu | ms_gpu_fp32 | ms_gpu_fp16 |
|---|---|---|---|---|---|---|---|---|
| unet | 6.63 | 26.5 | 26.5 | 648.3 | 368.6 | 2.7 | 11.9 | 10.0 |
| deeplabv3plus | 4.38 | 17.5 | 17.5 | 300.6 | 170.4 | 5.9 | 8.8 | 8.8 |

## Recomendación automática (a validar por el equipo)
Ningún modelo cumple ≤ 100 ms en CPU con ONNX en la CPU de Colab (2 vCPU, no representativa de la demo).

## Medición en la laptop de la demo (ONNX Runtime, CPU, batch 1, 512×512)
Intel Core i7-10610U @ 1.80 GHz, 32 GB RAM, Windows 11, onnxruntime 1.32.0 (`src/bench_onnx.py`).

| modelo | media (ms) | p50 (ms) | p95 (ms) | FPS |
|---|---|---|---|---|
| unet | 225.8 | 221.2 | 260.1 | 4.4 |
| deeplabv3plus | 71.9 | 68.1 | 98.5 | 13.9 |

Medición en frío, sin la app. En uso sostenido la CPU baja su frecuencia y DeepLabV3+ a 512×512 rinde ~8.7 FPS en la app; por eso el **modelo final es DeepLabV3+ a 288×512** (13.0 FPS sostenidos). Ver `docs/resolucion/comparacion_resolucion.md`, `docs/fase4_rendimiento.md` y `docs/analisis_errores.md` §6.
(Bloque agregado a mano: `compare_models.py` lo borra si se vuelve a ejecutar.)
