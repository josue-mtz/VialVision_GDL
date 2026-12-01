# Robustez y despliegue — VialVision GDL

## 1. Qué se probó y qué no
| Situación | Cómo se probó | Resultado |
|---|---|---|
| Archivo inexistente, vacío, no-video, corrupto a media reproducción | `scripts/probar_casos_limite.py` (11 casos automáticos) | La app avisa y sale con código 2 o termina limpio; sin `Traceback` |
| Imagen rota, en gris o con canal alfa | mismo script | Se omite la rota y se convierten las demás a BGR |
| Cámara inexistente / desconectada | prueba manual en laptop | Mensaje claro; reintenta ~10 s y cierra (`--reconnect-seconds`) |
| Umbrales extremos (conf 0 y 1.0) | mismo script | Sin errores |
| Modelo ausente | mismo script | Mensaje "No encuentro el modelo" |
| GPS: ruta simulada, archivo CSV/GPX, NMEA serial, respaldo fijo | `scripts/probar_fase5.py` (32 verificaciones) | 32/32 |
| Señal GPS perdida (serial sin datos > 3 s) | mismo script | Cambia al respaldo y lo declara en `gps_fuente` |
| Sin `--registrar` | mismo script | No crea archivos |
| CSV de registros ausente en el dashboard | mismo script | Mensaje claro, código 2 |
| **GPS serial con receptor real** | **no probado** (no se tuvo receptor) | Solo con tramas NMEA simuladas |
| Dashboard en vivo (servidor + navegador) | `scripts/probar_dashboard.py` y prueba con Chromium con cámara y GPS simulados | Registra con `gps_fuente = navegador` |
| **Rastreo en vivo con cámara y GPS reales en movimiento** | **no probado** | El GPS del navegador en una laptop usa Wi-Fi: precisión de decenas de metros o peor |
| Mapa base sin internet | `--sin-internet` y `mapa_estatico.png` | Los mapas base (OpenStreetMap/Esri) necesitan red |
| Lluvia, noche, parabrisas sucio, vibración | no probado | Riesgo abierto |

## 2. Robustez del modelo (datos distintos a los de entrenamiento)
- 51 fotos de Guadalajara: 8/31 daños detectados, 1/15 falsas alarmas sin daño y 4/5 alcantarillas marcadas como `reductor` (detalle en `MODEL_CARD.md` y `docs/analisis_errores.md`).
- Subir el umbral de confianza **no** corrige el cambio de dominio (con 0.9 no queda ninguna detección).
- Dentro de distribución, 25 de 155 imágenes de test con daño tienen IoU = 0 (Dash 4, Drone 21).
- Conclusión honesta: el sistema es una **prueba de concepto** con datos de otra ciudad; sirve para demostrar el flujo completo, no para operar sin reentrenar con datos locales.

## 3. Rendimiento y temperatura
La laptop (i7-10610U, 15 W) reduce frecuencia al calentarse: mismas pruebas de ONNX a 512×512 pasaron de 75.9 a 129.9 ms. Por eso:
- Se midió siempre **sostenido** (1,500 cuadros), no en frío: 13.0 FPS (media 79.7 ms, p95 109.2 ms).
- Perillas: `--stride N` (inferir 1 de cada N cuadros), `--threads`, `--no-spin`, `--cv-threads`. `scripts/ajustar_rendimiento.py` busca la mejor combinación en cada equipo.
- El video sigue fluido aunque la inferencia sea más lenta: la lectura, la inferencia y el dibujado van en hilos separados y la app descarta cuadros viejos en vez de acumular retraso.

## 4. Ubicación: nunca depende de señal en interiores
Cadena de respaldo, en orden: GPS configurado (`--gps serial:COM3`, `archivo:ruta.gpx` o `sim`) → si falla o no hay fix reciente → ubicación de respaldo fija. Cada registro guarda `gps_fuente` (`gps`, `archivo`, `simulado` o `respaldo`) para que nadie confunda un punto real con uno simulado. En la demo se usa la ruta simulada (`data/ruta_demo_gdl.csv`): son 7 puntos aproximados en línea recta entre Catedral y Glorieta Minerva, **no** están ajustados a las calles.

## 5. Despliegue propuesto (piloto)
1. **Hardware:** laptop o mini-PC con CPU equivalente, cámara USB en el parabrisas, receptor GPS USB (ver `docs/costos.md`).
2. **Instalación:** `pip install -r requirements-app.txt`; copiar `models/deeplabv3plus_288x512.onnx`.
3. **Operación:** `python app/run.py --source 0 --registrar --gps serial:COM3 --registro registros/AAAA-MM-DD.csv`.
4. **Revisión:** al terminar el recorrido, abrir `python dashboard/servidor.py --csv registros/AAAA-MM-DD.csv` (o `python dashboard/mapa.py --csv ...`); una persona confirma cada punto (obligatorio para `reductor`) antes de enviar cuadrillas.
5. **Calibración local previa (necesaria):** grabar un recorrido en Guadalajara, etiquetar 20–30 imágenes con máscara y afinar el modelo antes de usar los datos para decisiones.
6. **Monitoreo:** revisar cada mes la tasa de puntos confirmados vs. descartados por la persona; si baja de lo aceptable, reentrenar. Guardar la versión del modelo (columna `modelo` del CSV).
7. **Privacidad y retención:** `--sin-capturas` si no se necesitan fotos; si se guardan, conservarlas solo el tiempo de revisión (propuesta: ≤ 30 días), con acceso restringido y sin identificar personas ni placas (ver `docs/informe_etico.pdf`).
8. **Reversión:** el modelo es un archivo `.onnx`; volver a una versión previa es reemplazar el archivo. El CSV es de solo adición y nunca se sobrescribe.

## 6. Riesgos abiertos
| Riesgo | Mitigación actual | Pendiente |
|---|---|---|
| Falsos topes por alcantarillas | Marca `revisar=1` | Entrenar con negativos difíciles |
| Daños no detectados | Ninguna automática | Datos locales; no usarlo como única fuente |
| Capturas con personas/placas | `--sin-capturas` | Desenfoque automático |
| Un punto de falla (una laptop) | CSV se escribe por registro | Respaldo periódico |
