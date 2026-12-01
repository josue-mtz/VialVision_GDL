# Model Card — VialVision GDL (v1.0)

Segmentación semántica de daños en el pavimento (baches, grietas, piel de cocodrilo y reductores de velocidad) para apoyar la
inspección de calles de Guadalajara a partir de video de un vehículo.

## 1. Detalles del modelo
| | |
|---|---|
| Arquitectura | DeepLabV3+ con encoder MobileNetV2 (`segmentation_models_pytorch`) |
| Entrada | imagen RGB redimensionada a **288×512** (alto×ancho, sin conservar proporción), normalización ImageNet |
| Salida | mapa de 6 clases por píxel: `background`, `grieta_longitudinal`, `grieta_transversal`, `piel_cocodrilo`, `bache`, `reductor` |
| Parámetros / tamaño | 4.38 M · 17.5 MB (ONNX, fp32) |
| Entrenamiento | 30 épocas (mejor: época 27), AdamW lr 3e-4 wd 1e-4, coseno, lote 16, paciencia 10, AMP, semilla 42; pérdida = entropía cruzada con pesos por clase (recortados a 10) + Dice; aumentos: volteo horizontal, afín leve (±5°, escala 0.9–1.1), brillo/contraste, color |
| Formato de despliegue | ONNX (opset 17) con ONNX Runtime en CPU; paridad con PyTorch verificada (argmax idéntico en 100 % de los píxeles de prueba, diferencia máx. ~3e-5) |
| Archivos | `models/deeplabv3plus_288x512.onnx` (no se sube a git; se exporta con `notebooks/03` y `04`); código en `src/` y `app/` |
| Versión | v1.0-final · autor: Josué Uriel Martínez Ruíz (código 219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara |

## 2. Uso previsto
- **Uso previsto:** herramienta de **priorización asistida**: un vehículo municipal graba su recorrido, el sistema propone puntos con posible daño (clase, confianza, ubicación, captura) y una **persona revisa** antes de enviar una cuadrilla o registrar el daño.
- **Usuario principal:** dirección de obras públicas / servicios urbanos del municipio.
- **Usos NO previstos (no usar para):** sanciones o evidencia legal; asignar presupuesto o decidir por colonia sin inspección en sitio; conducción asistida o cualquier función de seguridad en tiempo real; identificar personas, placas o domicilios; ciudades, tipos de pavimento (adoquín, empedrado, terracería) o condiciones (lluvia, noche) no validados.

## 3. Datos
- **Entrenamiento:** IRD-Dataset (Zenodo, DOI 10.5281/zenodo.21370736), **calles de Bagdad, Irak** (dashcam, dron y celular). Se usó 1/4 (1,088 de 4,352 imágenes: 758 train / 165 val / 165 test) por limitaciones de cómputo.
- **Particiones sin fuga:** por celda geográfica de ~200 m (cada tramo completo en un solo split), semilla 42. Detalle en `docs/datasheet.md`.
- **Fuera de distribución:** 51 fotos propias de calles de Guadalajara (31 con daño, 15 sin daño, 5 con alcantarilla/rejilla), etiquetadas a nivel de imagen por mi, no entran al entrenamiento.
- **Calidad de etiquetas:** en una revisión manual de 20 etiquetas, 0 estaban mal y 8 eran parciales → error estimado **20 %**. Un solo anotador.

## 4. Métricas
Todas con IoU/mIoU por clase (la exactitud de píxeles engaña: ~88 % del área es fondo). "mIoU de daños" = promedio de las 5 clases de daño.

**Dentro de distribución (test del IRD, 165 imágenes; calculadas a 288×512):**
| mIoU daños (val / test) | grieta long. | grieta transv. | piel de cocodrilo | bache | reductor |
|---|---|---|---|---|---|
| 0.612 / **0.548** | 0.44 | 0.44 | 0.65 | 0.43 | 0.78 |

Por fuente de captura (mIoU de daños en test): Dash 0.34, Drone 0.27, Mobile 0.58. En las 10 imágenes de test sin daño, el falso daño fue 0.00 % del área.
Comparación (mismas particiones y semilla): U-Net MobileNetV2 512×512 0.592 y DeepLabV3+ 512×512 0.586 de mIoU de daños en test; se eligió 288×512 por velocidad (ver §6). Detalle en `docs/comparacion_modelos.md` y `docs/resolucion/comparacion_resolucion.md`.

**Fuera de distribución (Guadalajara, alarma = clase ≥ 0.5 % del cuadro con confianza media ≥ 0.70):**
| Métrica | Resultado |
|---|---|
| Fotos con daño donde se detecta alguna clase esperada | **8 / 31** (bache 6/19, reductor 2/7, grieta 0/5) |
| Falsas alarmas en fotos sin daño | 1 / 15 |
| Falsas alarmas en alcantarillas/rejillas (marcadas como `reductor`) | **4 / 5** |

Subir el umbral de confianza no lo arregla: con 0.8 los aciertos bajan a la mitad y con 0.9 no queda ninguna detección. Análisis completo de errores (sombra, grieta fina, daño pequeño, confusión piel de cocodrilo↔bache, relieve): `docs/analisis_errores.md`.

**Rendimiento en la laptop de la demo** (Intel Core i7-10610U, 32 GB, Windows 11, ONNX Runtime, CPU): 13.0 FPS sostenidos de extremo a extremo (1,500 cuadros, latencia media 79.7 ms, p95 109 ms); 12.96 FPS con ventana. Detalle en `docs/fase4_rendimiento.md`.

## 5. Sesgos y limitaciones identificadas
| Sesgo / limitación | Evidencia | Efecto |
|---|---|---|
| **Cambio de dominio** (entrenado con Bagdad, usado en Guadalajara) | 8/31 aciertos OOD frente a mIoU 0.55 dentro de distribución | Muchos daños reales no se detectan |
| **Sesgo por tipo de superficie y entorno** | el IRD casi no tiene banquetas, rejillas ni otros fondos urbanos; un tope (img3) se marcó 45 % como piel de cocodrilo con conf 0.94 | Calles con pavimento o entorno distinto al de Bagdad (p. ej. adoquín o empedrado, **no evaluados**) probablemente se tratarían peor: riesgo de **inequidad territorial** si se priorizara solo por la salida del modelo |
| **Sesgo de escala/cámara** | Dash y Drone (daño pequeño y lejano) rinden peor que Mobile (de cerca); bache en Dash 0.00 | Se pierden baches lejanos; `reductor` solo se aprende de fotos de celular de cerca |
| **Desbalance de clases** | grietas ≈ 0.3 % de los píxeles | Grietas finas: IoU 0.44 dentro y 0/5 fuera de distribución |
| **Objetos parecidos** | 4/5 rejillas/alcantarillas → `reductor` | Falsos topes |
| **Etiquetas ruidosas** | 20 % de error estimado, un anotador | Techo de calidad bajo |
| **Resolución reducida (288×512)** | −0.038 de mIoU de daños frente a 512×512; más confusión piel de cocodrilo→bache en dron | Costo aceptado para llegar a 10 FPS |

**Mitigaciones concretas implementadas en la app:**
1. Registro solo con confianza media ≥ 0.70 y área mínima 0.5 % (ajustables).
2. **Persistencia:** la clase debe aparecer en ≥ 3 cuadros inferidos seguidos; un punto por evento y eliminación de duplicados (misma clase a < 15 m y < 20 s).
3. **Revisión humana obligatoria para `reductor`** (columna `revisar=1`, borde punteado en el mapa) por el 80 % de falsas alarmas en alcantarillas.
4. La ubicación declara su origen (`gps_fuente`: gps, simulado, archivo o respaldo).
5. Capturas opcionales (`--sin-capturas` para no guardar imágenes de la vía pública).

**Mitigaciones propuestas, no implementadas:** etiquetar con máscara 20–30 fotos de Guadalajara y afinar el modelo; agregar alcantarillas, rejillas y banquetas como fondo (negativos difíciles); desenfocar caras y placas en las capturas; más datos del IRD (se usó 1/4).

## 6. Decisiones relevantes
- **288×512 en lugar de 512×512:** a 512×512 el modelo hizo 72 ms en frío en la laptop, pero la CPU (15 W) baja su frecuencia al calentarse (75.9 → 129.9 ms en cuatro corridas seguidas) y la app sostenía solo ~8.7 FPS. A 288×512 sostiene 13 FPS.
- **DeepLabV3+ sobre U-Net:** calidad equivalente (0.586 vs 0.592 a 512×512) y 3× más rápido en CPU (U-Net: 4.4 FPS en la laptop).
- **6 clases** (grieta longitudinal y transversal por separado) aunque son difíciles de distinguir: se conservó la taxonomía de la rúbrica.

## 7. Consideraciones éticas
Ver `docs/informe_etico.pdf`: privacidad de las capturas (personas y placas), riesgo de vigilancia o uso para otros fines, equidad territorial, rendición de cuentas y supervisión humana.

## 8. Cómo usarlo
```
pip install -r requirements-app.txt
python app/run.py --source video.mp4 --registrar          # detección + registro con ubicación
python dashboard/servidor.py                               # mapa en vivo (o: python dashboard/mapa.py)
```
Pruebas: `python scripts/probar_casos_limite.py` y `python scripts/probar_fase5.py`.
