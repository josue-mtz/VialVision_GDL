# Robustez, optimización y despliegue — VialVision GDL

## 1. Modelo optimizado y tabla de latencia (antes y después)
El modelo entrenado en PyTorch se **exportó a ONNX (opset 17)** y se ejecuta con ONNX Runtime en CPU. Además se redujo la entrada a **288×512** (reentrenando, no solo redimensionando). La paridad con PyTorch se verificó: diferencia máxima ~3e-5 y **mismo argmax en el 100 % de los píxeles**. No se usó cuantización.

**Latencia por cuadro (ms, media) en Colab (CPU de 2 vCPU y GPU T4)** — `eval/benchmark_*_colab.json`:

| Modelo | Entrada | PyTorch CPU (antes) | **ONNX Runtime CPU (después)** | Mejora | PyTorch GPU fp32 | PyTorch GPU fp16 | Tamaño |
|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | 512×512 | 631.5 | 330.5 | 1.9× | 12.4 | 10.2 | 26.5 MB |
| DeepLabV3+ MobileNetV2 | 512×512 | 279.2 | 229.6 | 1.2× | 9.3 | 8.4 | 17.5 MB |
| **DeepLabV3+ MobileNetV2 (final)** | **288×512** | **160.5** | **83.4** | **1.9×** | 8.1 | 8.5 | **17.5 MB** |

**En la laptop de la demo** (Intel Core i7-10610U, 32 GB, Windows 11, ONNX Runtime, CPU), de extremo a extremo con la app (lectura + preproceso + modelo + posproceso + dibujo, 1,500 cuadros sostenidos): **13.0 FPS, 79.7 ms de media, p95 109.2 ms**; con ventana, 12.96 FPS. A 512×512 el mismo modelo sostenía solo ~8.7 FPS porque la CPU (15 W) baja su frecuencia al calentarse (mismo benchmark: 75.9 → 129.9 ms en cuatro corridas seguidas). Detalle: `docs/fase4_rendimiento.md`.

Decisiones: ONNX da 1.2–1.9× en CPU sin perder calidad; bajar la resolución a 288×512 costó −0.038 de mIoU de daños en test (0.586 → 0.548) y es lo que permitió llegar a ≥ 10 FPS sostenidos.

## 2. Robustez ante perturbaciones de cámara
`src/robustez.py` aplica a las imágenes de test (con máscara real) brillo bajo/alto, niebla, ruido, desenfoque de movimiento, compresión JPEG y rotación en dos severidades, usa el mismo motor que la app y mide el cambio del mIoU de daños y las falsas alarmas.
- Cuaderno: `eval/robustez.ipynb` · tabla: **`docs/robustez_resultados.md`** · figura: `docs/figuras/robustez.png` · CSV: `eval/robustez_deeplabv3plus_288x512.csv`.

## 3. Robustez de la app ante entradas inesperadas
| Situación | Cómo se probó | Resultado |
|---|---|---|
| Archivo inexistente, vacío, no-video, corrupto a media reproducción | `scripts/probar_casos_limite.py` (11 casos) | La app avisa y sale con código 2 o termina limpio; sin `Traceback` |
| Imagen rota, en gris o con canal alfa | mismo script | Se omite la rota y se convierten las demás a BGR |
| Cámara inexistente / desconectada | prueba manual en laptop | Mensaje claro; reintenta ~10 s y cierra (`--reconnect-seconds`) |
| Umbrales extremos (conf 0 y 1.0), sin detecciones, confianza baja | mismo script | Sin errores; sin detección solo se muestra el video |
| Modelo ausente | mismo script | Mensaje «No encuentro el modelo» |
| GPS: ruta simulada, archivo CSV/GPX, NMEA serial, Windows, navegador, respaldo fijo | `scripts/probar_fase5.py` (32) y `scripts/probar_dashboard.py` (18) | Todas pasan |
| Señal GPS perdida | mismo script | Cambia al respaldo y lo declara en `gps_fuente` |
| Dashboard: cuadro corrupto, sin rastreo activo, latitud inválida, sin modelo | `scripts/probar_dashboard.py` | Respuesta de error controlada; no se cae el servidor |
| **No probado** | — | GPS USB con receptor real; rastreo con cámara y GPS reales en movimiento; lluvia nocturna, parabrisas sucio, vibración; otro hardware |

## 4. Robustez fuera de distribución (Guadalajara)
51 fotos propias: 8/31 daños detectados, 1/15 falsas alarmas sin daño, 4/5 alcantarillas marcadas como `reductor` (`MODEL_CARD.md`, `docs/analisis_errores.md`). Subir el umbral de confianza no lo corrige (con 0.9 no queda ninguna detección). Dentro de distribución, 25 de 155 imágenes de test con daño tienen IoU = 0 (Dash 4, Drone 21). Auditoría por subgrupos: `eval/auditoria_subgrupos.ipynb`. Interpretabilidad (en qué se fija el modelo): `docs/interpretabilidad.md`.
**Conclusión:** prueba de concepto con datos de otra ciudad; sirve para demostrar el flujo completo y requiere revisión humana y datos locales antes de operar.

## 5. Ubicación: nunca depende de señal en interiores
Cadena: GPS configurado (`--gps windows`, `serial:COM3`, `archivo:ruta.gpx`, `sim`, o el GPS del navegador en el dashboard) → si falla o no hay fix reciente → ubicación de respaldo fija. Cada registro guarda `gps_fuente` (`gps`, `windows`, `navegador`, `archivo`, `simulado` o `respaldo`). La ruta simulada (`data/ruta_demo_gdl.csv`) son 7 puntos aproximados en línea recta entre Catedral y Glorieta Minerva, **no** ajustados a las calles. El GPS del navegador en una laptop usa Wi-Fi: precisión de decenas de metros o peor.

## 6. Despliegue propuesto (piloto)
1. **Hardware:** laptop o mini-PC con CPU equivalente, cámara USB en el parabrisas, receptor GPS USB (ver `docs/costos.md`).
2. **Instalación:** `pip install -r requirements-app.txt`; copiar `models/deeplabv3plus_288x512.onnx`.
3. **Operación:** `python dashboard/servidor.py` → «Iniciar rastreo en vivo», o `python app/run.py --source 0 --registrar --gps serial:COM3 --registro registros/AAAA-MM-DD.csv`.
4. **Revisión:** al terminar el recorrido, abrir el dashboard (`python dashboard/servidor.py --csv registros/AAAA-MM-DD.csv`); una persona confirma cada punto (obligatorio para `reductor`) antes de enviar cuadrillas.
5. **Calibración local previa (necesaria):** grabar un recorrido en Guadalajara, etiquetar 20–30 imágenes con máscara y afinar el modelo antes de usar los datos para decidir.
6. **Monitoreo:** cada mes, tasa de puntos confirmados vs. descartados; si baja de lo aceptable, reentrenar. La columna `modelo` del CSV guarda la versión.
7. **Privacidad y retención:** `--sin-capturas` si no se necesitan fotos; si se guardan, conservarlas solo el tiempo de revisión (propuesta ≤ 30 días), con acceso restringido (ver `docs/informe_etico.pdf`).
8. **Reversión:** el modelo es un archivo `.onnx`; volver a una versión previa es reemplazar el archivo. El CSV es de solo adición.

## 7. Riesgos abiertos
| Riesgo | Mitigación actual | Pendiente |
|---|---|---|
| Falsos topes por alcantarillas | Marca `revisar=1` | Entrenar con negativos difíciles |
| Daños no detectados | Ninguna automática | Datos locales; no usarlo como única fuente |
| Capturas con personas/placas | `--sin-capturas` | Desenfoque automático |
| Un punto de falla (una laptop) | El CSV se escribe por registro | Respaldo periódico |
