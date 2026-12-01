---
title: "Defensa técnica — VialVision GDL"
---
Josué Uriel Martínez Ruíz (código 219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara

## 1. Resumen en 30 segundos
Un modelo de segmentación (DeepLabV3+ con MobileNetV2) recibe video de un vehículo, marca baches, grietas, piel de cocodrilo y reductores, y registra cada detección válida con hora, ubicación, clase y confianza en un CSV; un mapa muestra los puntos y un resumen por tipo. Corre en CPU a 13 FPS sostenidos. **Está entrenado con calles de Bagdad**, por lo que es una prueba de concepto con revisión humana.

## 2. Flujo de extremo a extremo
Video/cámara → hilo lector → hilo de inferencia (redimensiona a 288×512, normaliza, ONNX Runtime) → filtro (área ≥ 0.5 % y confianza media ≥ 0.70) → Registrador (persistencia 3 cuadros, dedup 15 m/20 s) + GPS (con respaldo) → CSV + capturas → `dashboard/mapa.py` → mapa HTML, PNG y resumen JSON.

| Archivo | Función |
|---|---|
| `src/` | datos, particiones, entrenamiento, evaluación, exportación ONNX |
| `app/detector.py` | preprocesado idéntico al de entrenamiento, inferencia y criterio de detección válida |
| `app/run.py` | hilos, ventana, HUD, banderas |
| `app/gps.py` | proveedores de ubicación y cadena de respaldo |
| `app/registro.py` | eventos, deduplicación, CSV, capturas |
| `dashboard/mapa.py` | mapa HTML de solo lectura (sin Folium) y respaldo estático |
| `dashboard/servidor.py` + `web/index.html` | dashboard en vivo: el navegador manda cámara y GPS, el servidor corre el mismo detector y registrador |

## 3. Decisiones técnicas y por qué
| Decisión | Alternativa | Razón / evidencia |
|---|---|---|
| Segmentación y no solo cajas | Detector tipo YOLO | El dataset trae máscaras y el área del daño sirve para filtrar |
| 6 clases | Menos clases | La rúbrica lo pide; grietas siguen siendo difíciles (IoU 0.44) |
| 1/4 del dataset | Todo | Cómputo gratuito de Colab; split por celda geográfica evita fuga |
| MobileNetV2 | ResNet | Debe correr en CPU en tiempo real |
| Pesos de clase con tope 10 + Dice | Sin tope / sin Dice | El tope se eligió por precaución ante el desbalance (~0.3 % de píxeles); no se midieron por separado los efectos del tope, Dice ni preentrenamiento |
| DeepLabV3+ sobre U-Net | U-Net (test 0.592) | Calidad igual (0.586) y ~3× más rápido en CPU (U-Net 4.4 FPS) |
| 288×512 sobre 512×512 | Mantener 512 | 512×512 sostenía ~8.7 FPS por calentamiento de la CPU; 288×512 sostiene 13.0 FPS; costo −0.038 de mIoU |
| ONNX Runtime | PyTorch en la laptop | Sin dependencias pesadas; paridad verificada (mismo argmax 100 %) |
| Persistencia + dedup | Registrar cada cuadro | Evita miles de filas por un mismo bache |
| `revisar` para `reductor` | Confiar en el modelo | 4/5 rejillas confundidas |

## 4. Resultados
| Medida | Valor |
|---|---|
| mIoU de daños val / test | 0.612 / 0.548 |
| IoU test: long / transv / piel / bache / reductor | 0.44 / 0.44 / 0.65 / 0.43 / 0.78 |
| Por fuente (mIoU test): Dash / Drone / Mobile | 0.34 / 0.27 / 0.58 |
| Guadalajara (51 fotos) | 8/31 daños; 1/15 falsas alarmas sin daño; 4/5 rejillas como `reductor` |
| Velocidad sostenida (i7-10610U, CPU) | 13.0 FPS; media 79.7 ms; p95 109.2 ms |
| Tamaño | 4.38 M parámetros, 17.5 MB |

## 5. Preguntas probables
**¿Por qué el resultado en Guadalajara es tan bajo?** Entrené con Bagdad. Hay cambio de dominio: otro asfalto, otras cámaras y poca variedad de fondos. No lo oculto: está medido y documentado.

**¿Por qué no subir el umbral de confianza para evitar falsas alarmas?** Lo probé: con 0.8 los aciertos bajan a la mitad y con 0.9 no hay detecciones. El modelo es poco confiable en sus propias probabilidades fuera de su dominio.

**¿Por qué mIoU y no exactitud?** El 88 % de los píxeles es fondo; un modelo que dice "todo fondo" tendría 88 % de exactitud.

**¿Hay fuga entre train y test?** Se agruparon las imágenes por celda geográfica de ~200 m y cada grupo va a un solo split. Test no se usó para elegir hiperparámetros ni punto de parada (se usó val).

**¿Qué tan confiable es la etiqueta?** Revisé 20: 0 mal, 8 parciales → ~20 % de error estimado; un solo anotador.

**¿Cómo sé que cumple los 10 FPS?** Se midió de extremo a extremo (lectura, preprocesado, inferencia, post-proceso y dibujado): 13.0 FPS en 1,500 cuadros, y 12.96 FPS con ventana. A 512×512 no cumplía de forma sostenida (8.7 FPS), por eso cambié la resolución.

**¿Y si no hay GPS (interiores)?** Cadena de respaldo: GPS → ruta simulada o archivo → ubicación fija; cada fila declara su `gps_fuente`. La demo usa una ruta simulada (aproximada, en línea recta, no ajustada a calles).

**¿Qué no probaste?** GPS serial real, lluvia/noche, otro hardware, adoquín, y el rastreo en vivo del navegador con una cámara y un GPS reales en movimiento (se probó con una cámara y una ubicación simuladas); el PNG estático es el respaldo del mapa.

**¿Cómo se evita duplicar un bache?** El evento necesita 3 cuadros inferidos con la clase, tolera 2 fallos, termina tras 5 ausencias, y descarta misma clase a menos de 15 m y 20 s.

**¿Qué haría con más tiempo?** Etiquetar 20–30 fotos locales con máscara y afinar; negativos difíciles (rejillas, banquetas); usar todo el IRD; desenfoque de caras/placas; segundo anotador.

**¿Es ético?** Ver `docs/informe_etico.pdf`: supervisión humana, privacidad, equidad territorial, no vigilancia.

## 6. Demostración en vivo (guion de 3 comandos)
```
python app/run.py --source video.mp4 --registrar --gps sim
python dashboard/servidor.py     # mapa en vivo; botón «Iniciar rastreo en vivo»
# o, sin servidor: python dashboard/mapa.py  y abrir registros/mapa.html
```
Plan B: `mapa_estatico.png` y `registros/detecciones.csv` ya generados.
