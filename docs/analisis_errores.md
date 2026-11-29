# Análisis de errores — VialVision GDL (Fase 3)

**Modelo analizado:** U-Net + MobileNetV2 (512×512), el de mejor mIoU de daños en validación (0.637 vs 0.615 de DeepLabV3+).
La elección final se confirma con la medición de velocidad en la laptop (ver sección 6).
**Evidencia:** `eval/errores_unet_test_peores.png`, `eval/errores_unet_test.csv`, `eval/subgrupos_unet_test.csv`,
`eval/ood_unet.csv`, `eval/ood_unet_hoja.png`, `eval/ood_unet_resumen.json`, `eval/ood_unet_barrido_umbrales.csv`.

## 1. Resumen
1. **Dentro de distribución** (test del IRD) el modelo rinde razonablemente: mIoU de daños 0.592 (grieta long. 0.43, grieta transv. 0.51, piel de cocodrilo 0.70, bache 0.52, reductor 0.81). Prácticamente **no inventa daño**: en las 10 imágenes de test sin daño, el falso daño máximo fue 0.002 % del área.
2. **Fuera de distribución** (51 fotos de Guadalajara) el rendimiento cae: solo **7 de 31** fotos con daño acertaron alguna clase esperada (bache 5/19, reductor 2/7, grieta 0/5), y **4 de 5** alcantarillas/rejillas se marcaron como `reductor`. Es la limitación principal del sistema.
3. La causa más probable es el **cambio de dominio** (entrenado con calles de Bagdad; en test solo aparece `reductor` en la fuente Mobile) y la **escala del daño** (pequeño y lejano falla; de cerca funciona).
4. **Subir el umbral de confianza no lo arregla** (sección 4.3): hay falsos positivos con confianza alta y aciertos con confianza media.

## 2. Auditoría por subgrupos (fuente de captura, test)

| Fuente | Imágenes | IoU grieta long. | IoU grieta transv. | IoU piel cocodrilo | IoU bache | IoU reductor | mIoU daños |
|---|---|---|---|---|---|---|---|
| Dash (cámara en vehículo) | 38 | 0.48 | 0.52 | 0.41 | **0.01** | — | 0.35 |
| Drone | 82 | **0.08** | 0.38 | 0.59 | 0.10 | — | 0.23 |
| Mobile | 45 | 0.41 | 0.57 | 0.80 | 0.66 | 0.81 | 0.65 |

- Mobile rinde mucho mejor que Dash y Drone. **Dash es la cámara más parecida al uso real (vehículo municipal) y es de las peores**, sobre todo en bache.
- **Cuidado con el soporte:** en el test de Dash solo hay **2 imágenes con bache** y en Drone solo 1 con grieta longitudinal, así que esas cifras son frágiles (indican una tendencia, no una medición precisa). En test, `reductor` solo aparece en Mobile (0 imágenes en Dash y en Drone), por eso su IoU de 0.81 viene únicamente de fotos de celular de cerca.
- Hipótesis: Dash y Drone muestran el daño pequeño y lejano (a 512 px se pierde detalle); Mobile lo muestra de cerca.

## 3. Errores dentro de distribución (test del IRD)

13 de las 155 imágenes de test con daño tienen IoU = 0 (Dash 2, Drone 11, Mobile 0). Casos representativos (galería `errores_unet_test_peores.png`):

| # | Imagen | Tipo de error | Qué pasó (evidencia) | Hipótesis de causa |
|---|---|---|---|---|
| B1 | Dash_0248 | **Sombra / bajo contraste** | Etiqueta `piel_cocodrilo` ocupa 5.3 % del área bajo una sombra grande; el modelo solo marca una línea de 0.02 % | La sombra cubre la textura que define la clase; el polígono etiquetado es grueso y no corresponde a una textura visible |
| B2 | Dash_0330 | **Grieta fina real no etiquetada + bache pequeño perdido** | Etiqueta: `bache` 0.39 %. El modelo marca `grieta_longitudinal` 1.07 % (la grieta sí se ve a lo largo del carril) y no el bache | La anotación omitió la grieta (etiqueta incompleta, no solo error del modelo); el bache es pequeño y lejano y se pierde al reducir a 512 px |
| B3 | Drone_0297, 0299, 0314, 0398, 0403 | **Daño pequeño en imagen oscura (no detectado)** | Etiquetas de 0.1–1.7 % del área; predicción vacía en las cinco | Poca luz + objetos pequeños en vista de dron; el redimensionado a 512 px los reduce a pocos píxeles |
| B4 | Drone_0346, 0347, 0394, 0409 | **Confusión `piel_cocodrilo` ↔ `bache`** | Etiqueta `piel_cocodrilo` (0.6–2.2 %); el modelo predice `bache` (0.5–1.4 %) en esas mismas zonas | Los parches/huecos pequeños y redondos son ambiguos en vista cenital: lo que distingue un bache de piel de cocodrilo es la profundidad, que no se ve desde arriba |

Los "5 tipos de error" de la rúbrica quedan cubiertos así: **sombra** (B1), **grieta fina** (B2 y 4.2-E), **bache poco profundo / pequeño** (B2, B3), **reflejo** (A2), **tope no pintado / confusión de relieve** (A4), **oclusión**: no se observó un caso claro en las galerías (lo declaramos en lugar de inventarlo).

## 4. Fuera de distribución: 51 fotos de calles de Guadalajara

### 4.1 Método
Etiquetado manual **a nivel de imagen** (`docs/ood_etiquetas.csv`): qué hay en cada foto (`bache`, `grieta`, `reductor`, `ninguno`, o `alcantarilla` = objeto que NO es daño pero se parece). No hay máscaras, así que **no se calcula IoU**: se reporta si el modelo da una alarma válida (área ≥ 0.5 % de la imagen y confianza media ≥ 0.70).
Un solo anotador (el autor); 31 fotos con daño, 15 sin daño y 5 con alcantarilla/rejilla.

### 4.2 Resultados (umbral conf ≥ 0.70, área ≥ 0.5 %)

| Métrica | Resultado |
|---|---|
| Falsos positivos en fotos **sin daño** | 1/15 (6.7 %): img48 (banqueta marcada `piel_cocodrilo`) |
| Falsos positivos en **alcantarillas/rejillas** | **4/5 (80 %)**: img30, 31, 36, 45 marcadas `reductor` |
| Fotos **con daño** donde se detecta alguna clase esperada | **7/31 (22.6 %)** |
| — bache | 5/19 (26 %): img11, 13, 33, 40, 44 |
| — reductor | 2/7 (29 %): img3, img19 |
| — grieta | 0/5 |

Errores por tipo:

| # | Imágenes | Tipo de error | Qué pasó | Hipótesis de causa (por verificar) |
|---|---|---|---|---|
| A1 | img30, 31, 36, 45 | **Objeto parecido (falso positivo)** | Rejillas/coladeras metálicas marcadas `reductor` | En el IRD `reductor` viene de fotos de celular de cerca; las ranuras paralelas de una rejilla se parecen al relieve de un tope |
| A2 | img1, 2, 15, 16, 17, 22, 34, 35, 43, 50… (14 de 19 baches sin detectar) | **Bache lejano / con agua / reflejo (no detectado)** | Los baches que sí se detectan son sobre todo de cerca; los de vista de calle o con agua no | Escala (el daño ocupa pocos píxeles a 512) y agua que refleja el cielo; en Dash de test solo hay 2 imágenes con bache |
| A3 | img1, 8, 27, 42 | **Bache etiquetado, predicho como `piel_cocodrilo`** | La zona dañada se segmenta como piel de cocodrilo en lugar de bache | Parches y bordes irregulares se parecen a piel de cocodrilo (misma confusión que B4) |
| A4 | img20, 23 (reductor→bache) e img51 (bache→reductor) | **Confusión de relieve** | Un tope se predice como bache y un bache como tope | Lo que distingue ambos es si el relieve sube o baja; con una sola imagen 2D y textura asfáltica similar el modelo no lo ve |
| A5 | img7, 18, 24, 37, 47 | **Grieta fina (no detectada)** | Solo img37 tuvo una detección (transversal, 0.26 % del área, conf 0.89) | Verificamos que **no es culpa del umbral de área**: bajarlo a 0.005 % solo recupera esa 1 de 5. Las grietas finas se pierden al reducir a 512 px |
| A6 | img48 (banqueta), img5 e img27 (zonas de cielo/edificio) | **Textura confundida** | `piel_cocodrilo` sobre banqueta y áreas que no son pavimento | El modelo no aprendió a ignorar lo que no es calle: el IRD casi no tiene banquetas ni cielo despejado |

Además, img3 (adoquín con "TOPE" pintado) cuenta como acierto de `reductor`, pero también marca ~45 % del área como `piel_cocodrilo`; no se refleja en el conteo a nivel de imagen y se reporta aquí por separado.

### 4.3 ¿Ayuda cambiar los umbrales? (barrido en `eval/ood_unet_barrido_umbrales.csv`)

| conf mínima | área mínima | Acierto con daño | FP sin daño | FP alcantarillas |
|---|---|---|---|---|
| 0.5 | 0.5 % | 0.23 | 0.20 | 0.80 |
| 0.7 (actual) | 0.5 % | 0.23 | 0.07 | 0.80 |
| 0.7 | 2.0 % | 0.13 | 0.07 | 0.20 |
| 0.9 | 0.5 % | 0.06 | 0.00 | 0.80 |

Conclusión: **ningún umbral resuelve el problema**. Subir la confianza elimina los falsos positivos sin daño pero destruye los aciertos; un área mínima mayor reduce los falsos positivos en alcantarillas (0.8 → 0.2) pero baja los aciertos de 23 % a 13 %. Mantener conf ≥ 0.70 (requisito del proyecto) y tratar la salida como **herramienta de priorización con revisión humana**.

## 5. Mitigaciones propuestas (de mayor a menor impacto esperado; no se implementaron)
1. **Datos locales:** etiquetar con máscara 20–30 fotos de Guadalajara (CVAT) y afinar el modelo; es la mejora más directa contra el cambio de dominio.
2. **Negativos difíciles:** añadir como fondo (máscara toda en 0) fotos de alcantarillas, rejillas, banquetas y adoquín. Reservar otra mitad de las fotos solo para evaluar.
3. **Resolución / escala:** entrenar a mayor resolución o con aumento de zoom para daño pequeño (cuesta FPS; hay que medirlo).
4. **Más datos del IRD:** subir `--fraction` por encima de 0.25 (hoy se usa 1/4 por tiempo de cómputo).
5. **En la app (Fase 5):** exigir persistencia (la misma clase en ≥ N cuadros consecutivos) y área mínima por clase antes de registrar un punto; no registrar `reductor` automáticamente sin revisión, dado el 80 % de falsos positivos en alcantarillas.

## 6. Decisión del modelo
Calidad (test): U-Net 0.592 vs DeepLabV3+ 0.586 de mIoU de daños, **empate técnico**; en validación gana U-Net (0.637 vs 0.615). Tamaño: 6.63 M vs 4.38 M parámetros.
Velocidad medida en la laptop de la demo (ONNX Runtime, CPU, batch 1, 512×512, `src/bench_onnx.py`; Intel64 Family 6 Model 142 Stepping 12, Windows 11, onnxruntime 1.32.0):

| modelo | media (ms) | p50 (ms) | p95 (ms) | FPS |
|---|---|---|---|---|
| U-Net | 225.8 | 221.2 | 260.1 | 4.4 |
| DeepLabV3+ | 71.9 | 68.1 | 98.5 | 13.9 |

- **Modelo elegido: DeepLabV3+ (mobilenet_v2)**
- **Por qué:** es el único que supera los 10 FPS en la laptop de la demo (13.9 vs 4.4), con un mIoU de test equivalente (0.586 vs 0.592; diferencia dentro del ruido) y menos parámetros (4.38 M vs 6.63 M). Su p95 (98.5 ms) queda justo en el límite de 100 ms.
- **Salvedad:** son tiempos de inferencia pura. La app (decodificar video, preprocesar, dibujar) restará FPS; se mide de extremo a extremo en la Fase 4. Plan B si baja de 10 FPS: entrada de 288×512 y reentrenar.
- Las secciones 2–4 describen el baseline U-Net; los resultados de DeepLabV3+ se agregan al repetir el análisis con ese modelo.

## 7. Limitaciones de este análisis
- Evaluación fuera de distribución **a nivel de imagen**, sin máscaras; un solo anotador.
- Test pequeño por clase y por fuente (Dash: 2 imágenes con bache; `reductor` solo en Mobile).
- Las hipótesis de causa **no se probaron con experimentos de ablación**; son explicaciones consistentes con la evidencia, no demostraciones.
- El modelo se eligió con validación; test se usó una sola vez para reportar.
