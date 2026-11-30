# Fase 4 — Motor de inferencia en tiempo real: rendimiento y casos límite

## Cómo ejecutarlo (un solo comando)
```
python app/run.py --source mi_video.mp4
```
`--source` acepta un video, un índice de cámara (`0`, `1`…), una URL o una carpeta de imágenes. El modelo por defecto es
`models/deeplabv3plus_288x512.onnx` (modelo final; ver más abajo).

## Qué hace por cada cuadro
1. **Preprocesado idéntico al de entrenamiento:** redimensionado directo a 288×512 (alto×ancho) (sin conservar proporción, bilineal) y normalización ImageNet.
2. **Inferencia** con ONNX Runtime en CPU.
3. **Confianza por clase** = probabilidad softmax media de los píxeles asignados a esa clase.
4. **Detección válida** = la clase ocupa ≥ `--min-area` % del cuadro (0.5 %) **y** su confianza media ≥ `--conf` (0.70). Es el mismo criterio del análisis fuera de distribución (`eval/ood_*`) y el que usará la Fase 5 para registrar.
5. **Superposición:** máscara de color, contorno y etiqueta `clase confianza%` solo para detecciones válidas (`--show-all` muestra también las de baja confianza marcadas "(baja)"); panel con FPS, latencia, umbrales, modelo y hardware.

Hilos: uno lee/decodifica, otro preprocesa e infiere, el principal dibuja y muestra. Así el decodificado y el dibujo se solapan con el modelo.

## Hardware documentado
| Equipo | Detalle |
|---|---|
| CPU | Intel Core i7-10610U @ 1.80 GHz (4 núcleos / 8 hilos, 15 W) |
| RAM | 32 GB |
| SO | Windows 11 |
| Runtime | onnxruntime 1.32.0 (CPUExecutionProvider) |

La app guarda estos datos en el JSON de estadísticas (`--hardware "…"` para el texto del equipo).

## Modelo final: DeepLabV3+ a 288×512
A 512×512 el modelo no llegó a 10 FPS de forma sostenida en esta laptop. Su CPU (15 W) baja la frecuencia al calentarse: `bench_onnx.py` corrido
4 veces seguidas dio 75.9, 93.9, 117.3 y 129.9 ms por cuadro, y la app con el mejor ajuste de hilos solo llegó a 8.7 FPS.
Se reentrenó el **mismo modelo** (mismas particiones, semilla y loss) con entrada **288×512** (respeta la proporción 16:9 del video; 56 % de los píxeles) en `notebooks/04_resolucion_colab.ipynb`.

| modelo | entrada | mIoU daños val | mIoU daños test | bache (IoU test) | FPS app (laptop, sostenido) |
|---|---|---|---|---|---|
| DeepLabV3+ mobilenet_v2 | 512×512 | 0.615 | 0.586 | 0.54 | 8.7 (mejor ajuste de hilos; no cumple) |
| **DeepLabV3+ mobilenet_v2** | **288×512** | **0.612** | **0.548** | 0.43 | **13.0 (cumple)** |

Costo de calidad: −0.038 de mIoU de daños en test (en validación, −0.003). La mayor parte viene de `bache` en test (0.54 → 0.43), una clase con pocas imágenes por fuente en test, así que la cifra es frágil.
Es el precio de cumplir el tiempo real en el hardware de la demo. Detalle de la comparación: `docs/resolucion/comparacion_resolucion.md`.

## Rendimiento medido en la laptop de la demo
Mide de extremo a extremo (lectura + preproceso + modelo + posproceso + dibujo; se descartan los primeros 10 cuadros). Configuración por defecto, sin argumentos extra.

| Condición | Cuadros | FPS extremo a extremo | Latencia media (ms) | p95 (ms) | Solo modelo (ms) | ¿≥ 10 FPS? |
|---|---|---|---|---|---|---|
| App sin ventana, sostenido (`--benchmark --frames 1500`, ~2 min) | 1500 | **13.0** | 79.7 | 109.2 | 59.1 | sí |
| App con ventana, demo real (`eval/fase4_rendimiento_pantalla.json`) | 444 | **12.96** | 85.2 | 116.4 | 58.3 | sí |

Notas:
- Una corrida corta de 120 cuadros con la CPU fría dio ~19.5 FPS; no es representativa. Las cifras válidas son las sostenidas de la tabla.
- La latencia media está bajo 100 ms; el p95 queda un poco arriba (109–116 ms) por la variación al calentarse la CPU. La meta del proyecto (≥ 10 FPS **o** ≤ 100 ms por cuadro) se cumple en ambos criterios promedio.
- Equipo conectado a la corriente. Con batería o sin ventilación el rendimiento baja.
- `scripts/ajustar_rendimiento.py` prueba combinaciones de hilos; para este modelo la configuración por defecto fue la mejor (19.5 FPS en esa prueba corta). Con el modelo de 512×512 la mejor fue `--no-spin`.
- Plan de respaldo si en otro equipo no llega: `--display-width 720`, y como último recurso `--stride 2` (infiere 1 de cada 2 cuadros; la pantalla fluye pero la detección se actualiza a la mitad de velocidad).

## Casos límite (probados con `python scripts/probar_casos_limite.py`)
| Caso | Comportamiento |
|---|---|
| Umbral de confianza ajustable | `--conf`, barra "conf %" en la ventana, teclas `+`/`-`; también `--min-area` y barra "area x0.1%" |
| Cuadro sin detecciones | El panel dice "Sin danos detectados"; no se dibuja nada |
| Archivo inexistente, vacío o que no es video | Mensaje claro, código de salida 2, sin traceback |
| Video corrupto a media reproducción | Omite los cuadros dañados; si no se recupera tras 30 seguidos termina limpio con aviso y resumen |
| Cámara inexistente al arrancar | Mensaje claro, código de salida 2 |
| Cámara desconectada en ejecución | Muestra "CAMARA DESCONECTADA – reintentando", reabre cada segundo hasta `--reconnect-seconds` (10 s) y termina limpio |
| Imagen en gris, con canal alfa o ilegible | Se normaliza a 3 canales o se omite con aviso |
| Falla la inferencia en un cuadro | Se cuenta y se sigue; tras 10 seguidos termina limpio |
| Sin pantalla (`opencv-headless`, servidor) | Pasa solo a modo sin ventana |
| Ctrl+C | Cierra hilos y escribe el resumen |

Comprobado a mano en la laptop: con `--source 0`, al desconectar la cámara la app muestra el aviso, espera hasta 10 s a que vuelva y, si no vuelve, cierra la ventana limpiamente con el resumen.

## Limitaciones
- Los FPS dependen de la CPU, su temperatura y el tamaño del video. Con 1080p/4K el decodificado compite con el modelo por CPU; por eso la ventana usa `--display-width 960`.
- La calidad de la detección es la del análisis fuera de distribución de la Fase 3: en fotos de Guadalajara acierta ~1 de cada 4 fotos con daño y marca como daño parte de las alcantarillas y rejillas. En la demo con video propio se observó lo mismo: con confianza 0.70 aparecen sobre todo falsos baches (p. ej., ventanas), y la piel de cocodrilo solo se ve al bajar el umbral. La app no lo corrige; es una herramienta de priorización con revisión humana. Para la demo conviene un tramo con daño de cerca y buena luz, que es lo que mejor conoce el modelo.
