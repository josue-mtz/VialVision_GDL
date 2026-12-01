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
| 4 | App en tiempo real (ONNX Runtime, CPU) | `app/run.py`, `docs/fase4_rendimiento.md` · tag `fase4` |
| 5 | GPS + registro + dashboard + documentación | `app/gps.py`, `app/registro.py`, `dashboard/mapa.py` · tag `v1.0-final` |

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
Necesita `models/deeplabv3plus_288x512.onnx` (no se sube al repo; se exporta en el notebook 03 y queda en `VialVision/models` de Drive).
En pantalla: máscaras por clase, etiqueta con confianza, FPS y latencia en vivo. Teclas: `q` salir, `p`/espacio pausa, `,` y `.` velocidad del video (también la barra `vel`; `--vel-video 0.25|0.5|1|2|4|max`), `+`/`-` umbral de
confianza, `m` máscaras, `a` ver también las de baja confianza, `s` captura. Mediciones y casos límite: `docs/fase4_rendimiento.md`.
Prueba automática de casos límite: `python scripts/probar_casos_limite.py`.

## Registro con ubicación y dashboard (Fase 5)
```
# (pyserial solo si usas un GPS por USB: pip install pyserial)
python app/run.py --source mi_video.mp4 --registrar --gps sim          # registra detecciones válidas
python dashboard/mapa.py                                               # genera registros/mapa.html + mapa_estatico.png
python dashboard/servidor.py                                           # dashboard EN VIVO: http://localhost:8765
```
- **Detección válida:** confianza media ≥ 0.70 y área ≥ 0.5 % (`--conf`, `--min-area`); además debe persistir 3 cuadros inferidos y no repetirse (misma clase a < 15 m y < 20 s).
- **Ubicación (`--gps`):** `sim` (ruta de demostración, aproximada), `archivo:ruta.gpx|csv`, `windows` (ubicación del propio Windows, gratis, sin clave), `serial:COM3[@9600]` (GPS USB, NMEA) o `fijo`. Si falla, cae a una ubicación de respaldo; el CSV dice cuál se usó (`gps_fuente`). La demo nunca depende de señal en interiores.
- **Salida:** `registros/detecciones.csv` con `id, timestamp, t_video_s, lat, lon, gps_fuente, clase, confianza, area_pct, revisar, cuadro, captura, modelo, fuente_video` y capturas en `registros/capturas/` (`--sin-capturas` para no guardarlas).
- **Dashboard (`dashboard/servidor.py`):** solo se ve el mapa; la barra «VialVision» (con flecha) despliega el panel con resumen por tipo, lista de registros y botones. **Iniciar rastreo en vivo** pide permiso de cámara y GPS al navegador y registra lo que detecte (mismo modelo, filtro de confianza, persistencia y deduplicación que la app; guarda en `registros/detecciones.csv` con `gps_fuente = navegador`). Solo escucha en `127.0.0.1`. Cámara y GPS del navegador exigen abrirlo por `http://localhost` (por eso hay servidor).
- **Mapa de solo lectura (`dashboard/mapa.py`):** genera `registros/mapa.html` (mismo diseño, sin rastreo) + `mapa_estatico.png` de respaldo; `--excluir 3,7` omite ids; `--sin-internet` omite el mapa base. Sin Folium ni CDN.
- **Quitar / restaurar / descargar:** «Quitar este registro» (en cada punto o en la lista), «Quitar todos», «Restaurar» y «Descargar CSV» (baja solo los que no quitaste; el CSV original no cambia).
- **Favicon y logo:** `dashboard/favicon.png` se usa en la pestaña del navegador y en el espacio «LOGO» de la barra.
- Pruebas: `python scripts/probar_fase5.py` (32 verificaciones, sin cámara) y `python scripts/probar_dashboard.py` (servidor y rastreo en vivo con cuadros simulados).

## Resultados (modelo final: DeepLabV3+ MobileNetV2, 288×512)
| Medida | Valor |
|---|---|
| mIoU de daños, val / test (IRD, 165 imágenes) | 0.612 / 0.548 |
| IoU test: grieta long. / transv. / piel / bache / reductor | 0.44 / 0.44 / 0.65 / 0.43 / 0.78 |
| Guadalajara (51 fotos, fuera de distribución) | 8/31 daños detectados · 1/15 falsas alarmas · 4/5 alcantarillas como `reductor` |
| Velocidad sostenida en laptop i7-10610U (CPU) | 13.0 FPS (79.7 ms medios, p95 109 ms) |
| Tamaño | 4.38 M parámetros · 17.5 MB |

**Limitación principal:** el modelo se entrenó con calles de Bagdad; en Guadalajara pierde muchos daños y confunde alcantarillas con reductores. Es una prueba de concepto con revisión humana obligatoria.

## Documentación
`MODEL_CARD.md` · `docs/datasheet.md` · `docs/informe_etico.pdf` · `docs/costos.md` · `docs/robustez_y_despliegue.md` · `docs/defensa.pdf` · `docs/comparacion_modelos.md` · `docs/analisis_errores.md` · `docs/fase4_rendimiento.md`

### Guía para entender el proyecto

Consulta [`docs/guia_de_archivos.md`](docs/guia_de_archivos.md) para ver qué hace cada archivo,
cómo se conectan las fases y el significado de las columnas de `registros/detecciones.csv`.
