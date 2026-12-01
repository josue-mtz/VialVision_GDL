# VialVision GDL

Sistema de visión por computadora que **detecta, clasifica y georreferencia daños en el pavimento** (baches, grietas, piel de cocodrilo y reductores de velocidad) a partir del video de un vehículo municipal, y los muestra en un mapa web.

**Josué Uriel Martínez Ruíz (219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara** · Proyecto final: sistema de visión por computadora completo · versión `v1.0-final`

## 1. Problema y usuario
- **Problema:** los baches y grietas dañan vehículos y causan accidentes; para repararlos hace falta saber **dónde están y de qué tipo**. Ese levantamiento suele depender de reportes ciudadanos e inspecciones manuales.
- **Usuario:** personal de mantenimiento vial / obras públicas del municipio (y el conductor del vehículo que graba el recorrido).
- **Qué hace el sistema:** segmenta el daño en cada cuadro (6 clases: fondo, grieta longitudinal, grieta transversal, piel de cocodrilo, bache, reductor), muestra la confianza, y registra cada hallazgo con hora, ubicación, clase y captura en un CSV; un dashboard web lo muestra en un mapa. Es una herramienta de **priorización con revisión humana**, no sustituye la inspección. Detalle: `docs/caso_sector.pdf`.

## 2. Integrantes
| Nombre completo | Código | Escuela |
|---|---|---|
| Josué Uriel Martínez Ruíz | 219872726 | Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara |

## 3. Conjunto de datos (resumen)
- **IRD-Dataset** (Zenodo, DOI 10.5281/zenodo.21370736): 4,352 imágenes de **calles de Bagdad** con máscaras por píxel de 6 clases y tres fuentes de captura (Dash, Drone, Mobile). Se usa **1/4 (1,088 imágenes)** por límites de cómputo: 758 train / 165 val / 165 test.
- **Particiones sin fuga:** las imágenes se agrupan por celda geográfica de ~200 m (GPS del manifiesto) y cada grupo va completo a un solo split (`data/splits.csv`, `src/prepare_data.py`). El test no se usa para elegir hiperparámetros ni punto de parada.
- **Desbalance:** las grietas son ≈ 0.3 % de los píxeles → pesos de clase (tope 10) + Dice + aumento (`docs/figuras/eda_desbalance.png`).
- **Calidad de etiquetas:** 20 muestras revisadas, error estimado ≈ 20 %.
- **Fuera de distribución:** 51 fotos propias de Guadalajara (31 con daño, 15 sin daño, 5 con alcantarilla), etiquetadas a nivel de imagen; **no se publican** (privacidad).
- Ficha completa: [`docs/datasheet.md`](docs/datasheet.md). Las imágenes no están en el repo; instrucciones de descarga en [`scripts/download_data.md`](scripts/download_data.md).

## 4. Arquitectura y justificación
![Arquitectura](docs/figuras/arquitectura.png)

- **Modelo:** DeepLabV3+ con encoder MobileNetV2 (`segmentation_models_pytorch`), entrada **288×512**, 4.38 M parámetros, 17.5 MB, exportado a **ONNX** y ejecutado con ONNX Runtime en CPU.
- **Por qué DeepLabV3+ y no U-Net** (experimento propio, mismas particiones y semilla): calidad equivalente (mIoU de daños en test 0.586 vs. 0.592 a 512×512) y ~3× más rápido en CPU (U-Net: 4.4 FPS en la laptop de la demo). `docs/comparacion_modelos.md`.
- **Por qué 288×512 y no 512×512:** a 512×512 sostenía ~8.7 FPS en la laptop (la CPU baja su frecuencia al calentarse); reentrenado a 288×512 sostiene 13.0 FPS con −0.038 de mIoU de daños en test. `docs/fase4_rendimiento.md`.
- **Por qué ONNX:** 1.2–1.9× más rápido que PyTorch en CPU con el mismo resultado (mismo argmax en el 100 % de los píxeles). Tabla de latencia antes/después en `docs/robustez_y_despliegue.md`.
- **Detección válida:** una clase cuenta si ocupa ≥ 0.5 % del cuadro y su confianza media es ≥ 0.70 (ajustable); además debe persistir 3 cuadros y no repetirse (misma clase a < 15 m y < 20 s). `reductor` se marca para revisión humana (confunde alcantarillas).

## 5. Resultados principales
Modelo final: DeepLabV3+ MobileNetV2 288×512. Métricas por clase (IoU), no exactitud global (el 88 % de los píxeles es fondo).

| Medida | Valor |
|---|---|
| mIoU de daños, val / **test** (IRD, 165 imágenes) | 0.612 / **0.548** |
| IoU test: grieta long. / transv. / piel / bache / reductor | 0.44 / 0.44 / 0.65 / 0.43 / 0.78 |
| mIoU de daños por fuente (test): Mobile / Dash / Drone | 0.58 / 0.34 / 0.27 |
| Guadalajara (51 fotos, fuera de distribución) | 8/31 daños detectados · 1/15 falsas alarmas · 4/5 alcantarillas como `reductor` |
| **Velocidad sostenida** (laptop, CPU, ver hardware abajo) | **13.0 FPS** (79.7 ms medios, p95 109 ms) |
| Tamaño | 4.38 M parámetros · 17.5 MB |

**Hardware de la medición de FPS:** laptop con Intel Core i7-10610U @ 1.80 GHz (15 W), 32 GB de RAM, Windows 11, Python 3.14, ONNX Runtime 1.32.0 (CPU), sin GPU; 1,500 cuadros sostenidos de extremo a extremo (lectura + preproceso + modelo + posproceso + dibujo), equipo conectado a la corriente.

Más: curvas de entrenamiento y early stopping (`docs/figuras/deeplabv3plus_288x512_curves.png`), matriz de confusión, `docs/analisis_errores.md` (errores agrupados por causa), `eval/auditoria_subgrupos.ipynb`, `eval/robustez.ipynb` (+ `docs/robustez_resultados.md`), `docs/interpretabilidad.md`, `MODEL_CARD.md`.

## 6. Instalar y reproducir (5 comandos)
Requiere Python 3.11 y GPU para entrenar (se usó Colab con T4; ver `notebooks/`). El IRD se descarga según `scripts/download_data.md`.
`requirements.txt` configura el índice oficial de PyTorch para instalar sus ruedas CPU fijadas junto con las demás dependencias.
```bash
git clone https://github.com/josue-mtz/VialVision_GDL.git && cd VialVision_GDL
pip install -r requirements.txt
python src/prepare_data.py --images-root <IRD/images> --masks <IRD/SegmentationClass> --dst data/processed --fraction 0.25
python src/train.py --proc data/processed --name deeplabv3plus_288x512 --arch deeplabv3plus --encoder mobilenet_v2 --height 288 --width 512 --epochs 30 --ckpt-dir checkpoints/deeplabv3plus_288x512
python src/export_benchmark.py --names deeplabv3plus_288x512 --ckpt-root checkpoints --models-dir models
```
Semilla fija (42) en particiones y entrenamiento. Para solo usar la demo no hace falta entrenar: el modelo `.onnx` (no se sube a git) se genera con el último comando o se copia a `models/`. Los cuadernos de Colab con las corridas ejecutadas están en `notebooks/` y `eval/`.

## 7. Cómo correr la demo (un comando)
```bash
pip install -r requirements-app.txt          # solo numpy, OpenCV y ONNX Runtime (sin GPU, sin PyTorch)
python app/run.py --source mi_video.mp4 --registrar        # o --source 0 para cámara, o una carpeta de fotos
```
Las versiones fijadas para la demo (NumPy 2.4.4 y ONNX Runtime 1.32.0) requieren Python 3.11 o posterior.
En pantalla: máscaras por clase, etiqueta con confianza, FPS y latencia en vivo. Teclas: `q` salir, `p`/espacio pausa, `+`/`-` umbral de confianza, `,` y `.` velocidad del video, `m` máscaras, `a` ver también las de baja confianza, `s` captura. Casos límite probados: `python scripts/probar_casos_limite.py`.

**Dashboard con rastreo en vivo:**
```bash
python dashboard/servidor.py                 # abre http://localhost:8765
```
Solo se ve el mapa; la barra «VialVision» despliega el panel (resumen por tipo, lista de registros, quitar/restaurar y descargar CSV). **Iniciar rastreo en vivo** pide permiso de cámara y GPS al navegador y registra lo que detecte en `registros/detecciones.csv` (con `gps_fuente = navegador`). Para ver un CSV sin servidor: `python dashboard/mapa.py` → `registros/mapa.html`. Icono de la pestaña y logo: guarda `dashboard/assets/favicon.png`.

**Ubicación (`--gps` en la app):** `sim` (ruta de demostración aproximada), `archivo:ruta.gpx|csv`, `windows` (ubicación del propio Windows), `serial:COM3[@9600]` (GPS USB, NMEA) o `fijo`; si falla cae a una ubicación de respaldo y cada fila declara su fuente. La demo nunca depende de señal en interiores.

**Pruebas automáticas:** `python scripts/probar_fase5.py` (32), `python scripts/probar_dashboard.py` (17) y `python scripts/probar_casos_limite.py` (11).

## 8. Video de respaldo
Enlace: _(pendiente de agregar)_

## 9. Limitaciones
- **Cambio de dominio:** entrenado con calles de Bagdad; en 51 fotos de Guadalajara detecta 8 de 31 daños y marca 4 de 5 alcantarillas como `reductor`. Subir el umbral de confianza no lo corrige.
- **Sesgo por fuente y escala:** rinde mucho peor en Dash y Drone (daños pequeños y lejanos) que en fotos de celular de cerca; `reductor` solo existe en celular.
- **Etiquetas ruidosas** (~20 %) y un solo anotador; se usó 1/4 del dataset.
- **No evaluado:** lluvia nocturna, parabrisas sucio, adoquín/empedrado, GPS USB real y cámara y GPS reales en movimiento.
- El GPS del navegador en una laptop usa Wi-Fi (precisión de decenas de metros). La ruta simulada es aproximada.
- Es una prueba de concepto: requiere **revisión humana** y datos locales antes de operar. Ética y privacidad: `docs/informe_etico.pdf`.

## 10. Uso de IA generativa y créditos
- **IA generativa:** se usó **Claude (Anthropic)** como asistente para agilizar y depurar código (`src/`, `app/`, `dashboard/`, `scripts/`, cuadernos), cotejar métricas y como juez y una guía durante el proyecto, pero las decisiones del proyecto (6 clases, 1/4 del dataset, MobileNetV2, pesos de clase, qué modelo dejar) son mias, como tambien el diseño tambien quien ejecutó los entrenamientos y mediciones en Colab y en su laptop; los resultados reportados salen de esas corridas y de las pruebas automáticas del repositorio, que se registraron y en los diferente documentaciòn realizada.
- **Trabajos relacionados y atribución:**
Existen sistemas similares de detección de daño vial, como los de ciudades como Chicago, RoadBotics y Street Bump (Boston) y el trabajo de Maeda et al. (2018) con celulares. Este proyecto no copia código de ninguno: usa el IRD-Dataset (CC BY 4.0, DOI 10.5281/zenodo.21370736) con un modelo entrenado por mí y se diferencia en el registro con GPS y el dashboard en vivo.
- **Datos:** IRD-Dataset (Zenodo, DOI 10.5281/zenodo.21370736); CONCORNET2023 (corrosión en concreto, mexicano) se consideró y se descartó como conjunto de entrenamiento: no tiene estas clases.
- **Software:** PyTorch, `segmentation_models_pytorch`, albumentations, ONNX / ONNX Runtime, OpenCV, pandas, matplotlib.
- **Mapas base** del dashboard: © OpenStreetMap contributors y Esri (World Street Map / World Imagery), cargados desde sus servidores.

## Estructura del repositorio
```
README.md · MODEL_CARD.md · requirements.txt · requirements-app.txt · LICENSE · .gitignore
data/        splits.csv, manifiesto, ruta de demostración (no hay imágenes)
src/         preparación de datos, entrenamiento, evaluación, exportación, robustez, interpretabilidad
app/         demo en tiempo real (detector, GPS, registro)
dashboard/   servidor en vivo, mapa de solo lectura, página web (web/) y assets/ (favicon)
eval/        métricas, auditoría por subgrupos, robustez e interpretabilidad (cuadernos)
notebooks/   Colab: datos y EDA (00), U-Net (02), comparación (03), resolución final (04)
docs/        datasheet, caso_sector.pdf, costos, robustez_y_despliegue, informe_etico.pdf,
             interpretabilidad, defensa.pdf, analisis_errores, comparacion_modelos, fase4_rendimiento, figuras/
```
Historial por fases: tags `fase1` … `fase4` y `v1.0-final`.
