# Fase 4 — Motor de inferencia en tiempo real: rendimiento y casos límite

## Cómo ejecutarlo (un solo comando)
```
python app/run.py --source mi_video.mp4
```
`--source` acepta un video, un índice de cámara (`0`, `1`…), una URL o una carpeta de imágenes. El modelo por defecto es
`models/deeplabv3plus.onnx` (modelo final, ver `docs/analisis_errores.md` §6).

## Qué hace por cada cuadro
1. **Preprocesado idéntico al de entrenamiento:** redimensionado directo a 512×512 (sin conservar proporción, bilineal) y normalización ImageNet.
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

## Rendimiento medido (completar con tu laptop)
Mide de extremo a extremo (lectura + preproceso + modelo + posproceso + dibujo; se descartan los primeros 10 cuadros):
```
python app/run.py --source mi_video.mp4 --benchmark --hardware "Intel Core i7-10610U, 32 GB, Windows 11"
python app/run.py --source mi_video.mp4 --no-display --stats eval/fase4_rendimiento_sinventana.json --hardware "…" --max-frames 400
python app/run.py --source mi_video.mp4 --stats eval/fase4_rendimiento_pantalla.json --hardware "…"   # con ventana; cierra con q tras ~400 cuadros
```
| Condición | FPS extremo a extremo | Latencia media (ms) | p95 (ms) | Solo modelo (ms) | ¿≥ 10 FPS? |
|---|---|---|---|---|---|
| Referencia: solo inferencia ONNX (`bench_onnx.py`, laptop) | 13.9 | 71.9 | 98.5 | 71.9 | sí |
| App sin ventana (`--benchmark`) | _por medir_ | | | | |
| App con ventana (demo real) | _por medir_ | | | | |

Conectado a la corriente y en modo de alto rendimiento (esta CPU baja la frecuencia con calor o con batería).
Si la medición real queda justo en 10 FPS, ajustes en este orden: `--threads 4` o `--threads 8` (probar cuál rinde más), cerrar otras apps,
`--display-width 720`, y como último recurso `--stride 2` (infiere 1 de cada 2 cuadros: la pantalla va a >10 FPS pero la detección se
actualiza a la mitad de velocidad; hay que decirlo así en la defensa).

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

Pendiente de comprobar a mano en tu equipo (no se puede simular aquí): desconectar la cámara USB a media ejecución y volver a conectarla.

## Limitaciones
- Los FPS dependen de la CPU, su temperatura y el tamaño del video. Con 1080p/4K el decodificado compite con el modelo por CPU; por eso la ventana usa `--display-width 960`.
- La calidad de la detección es la del análisis de la Fase 3: en fotos de Guadalajara acierta ~1 de cada 4 fotos con daño y marca como daño parte de las alcantarillas. La app no lo corrige; es una herramienta de priorización con revisión humana.
