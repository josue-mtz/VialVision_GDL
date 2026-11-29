# Análisis de errores — VialVision GDL (Fase 3)

**Modelo analizado:** DeepLabV3+ + MobileNetV2 (512×512), el modelo final (sección 6): único que supera 10 FPS en la laptop de la demo.
El baseline U-Net se analizó igual y se menciona donde cambia la conclusión.
**Evidencia (DeepLabV3+):** `eval/errores_deeplabv3plus_test.csv`, `eval/errores_deeplabv3plus_test_peores.png`, `eval/errores_deeplabv3plus_test_falsos_pos.png`, `eval/subgrupos_deeplabv3plus_test.csv`,
`eval/ood_deeplabv3plus.csv`, `eval/ood_deeplabv3plus_hoja.png`, `eval/ood_deeplabv3plus_resumen.json`, `eval/ood_deeplabv3plus_barrido_umbrales.csv`. (Los equivalentes `*_unet_*` son el baseline.)

## 1. Resumen
1. **Dentro de distribución** (test del IRD) el modelo rinde razonablemente: mIoU de daños 0.586 (grieta long. 0.45, grieta transv. 0.48, piel de cocodrilo 0.67, bache 0.54, reductor 0.80). Prácticamente **no inventa daño**: en las 10 imágenes de test sin daño, el falso daño fue 0.00 % del área.
2. **Fuera de distribución** (51 fotos de Guadalajara) el rendimiento cae: solo **8 de 31** fotos con daño acertaron alguna clase esperada (bache 7/19, reductor 1/7, grieta 0/5), **3 de 5** alcantarillas/rejillas se marcaron como daño y **2 de 15** fotos sin daño dieron falsa alarma. Es la limitación principal del sistema. U-Net dio una imagen muy parecida (7/31; 4/5 en alcantarillas), así que **el problema es de datos/dominio, no de la arquitectura**.
3. La causa más probable es el **cambio de dominio** (entrenado con calles de Bagdad; en test solo aparece `reductor` en la fuente Mobile) y la **escala del daño** (pequeño y lejano falla; de cerca funciona). Son hipótesis, no se probaron con ablaciones.
4. **Mover los umbrales no lo arregla** (sección 4.3): subir la confianza quita falsos positivos pero también casi todos los aciertos.

## 2. Auditoría por subgrupos (fuente de captura, test)

| Fuente | Imágenes | IoU grieta long. | IoU grieta transv. | IoU piel cocodrilo | IoU bache | IoU reductor | mIoU daños |
|---|---|---|---|---|---|---|---|
| Dash (cámara en vehículo) | 38 | 0.49 | 0.48 | 0.43 | **0.00** | — | 0.35 |
| Drone | 82 | **0.17** | 0.40 | 0.52 | 0.19 | — | 0.26 |
| Mobile | 45 | 0.40 | 0.52 | 0.80 | 0.62 | 0.80 | 0.63 |

- Mobile rinde mucho mejor que Dash y Drone. **Dash es la cámara más parecida al uso real (vehículo municipal) y es de las peores**, sobre todo en bache (0.00).
- **Cuidado con el soporte:** en el test de Dash solo hay **2 imágenes con bache** y en Drone pocas con grieta longitudinal, así que esas cifras son frágiles (tendencia, no medición precisa). En test, `reductor` solo aparece en Mobile (0 imágenes en Dash y Drone), por eso su IoU de 0.80 viene únicamente de fotos de celular de cerca.
- Hipótesis: Dash y Drone muestran el daño pequeño y lejano (a 512 px se pierde detalle); Mobile lo muestra de cerca.
- Mismo patrón que U-Net (Dash 0.353, Drone 0.228, Mobile 0.649): la brecha entre fuentes no depende del modelo.

## 3. Errores dentro de distribución (test del IRD)

17 de las 155 imágenes de test con daño tienen IoU = 0 (Dash 3, Drone 14, Mobile 0); U-Net tenía 13. Casos representativos (galería `errores_deeplabv3plus_test_peores.png`; porcentajes = % del área de la imagen, del CSV de errores):

| # | Imagen | Tipo de error | Qué pasó (evidencia) | Hipótesis de causa |
|---|---|---|---|---|
| B1 | Dash_0248 | **Sombra / bajo contraste** | Etiqueta `piel_cocodrilo` 5.3 % del área; el modelo no predice nada | La sombra cubre la textura que define la clase; el polígono etiquetado es grueso y no corresponde a una textura visible |
| B2 | Dash_0330, Dash_0078 | **Grieta fina + bache pequeño perdido** | Dash_0330: etiqueta `bache` 0.39 %; el modelo marca `grieta_longitudinal` 1.07 % y no el bache. Dash_0078: etiqueta `bache` 0.07 %; el modelo marca grietas (0.5 % long., 1.3 % transv.) | Baches pequeños y lejanos que se pierden al reducir a 512 px; el modelo responde a grietas que la anotación no incluye (etiqueta incompleta, no solo error del modelo) |
| B3 | Drone_0297, 0299, 0314, 0398, 0403, 0344, 0369, 0388, 0468 | **Daño pequeño no detectado (vista de dron)** | Etiquetas `piel_cocodrilo` / `bache` de 0.1–3.9 % del área; predicción vacía en las nueve | Objetos pequeños en vista de dron; el redimensionado a 512 px los reduce a pocos píxeles. (Drone_0344, 0369, 0388 y 0468 ocupan 1.2–3.9 %, no son tan pequeñas y aun así no se detectan: apunta también a una textura poco distintiva desde arriba) |
| B4 | Drone_0347, 0394, 0409 | **Confusión `piel_cocodrilo` ↔ `bache`** | Etiqueta `piel_cocodrilo` (0.6–2.2 %); el modelo predice `bache` (0.2–0.6 %) | Los parches/huecos pequeños y redondos son ambiguos en vista cenital: lo que distingue un bache de piel de cocodrilo es la profundidad, que no se ve desde arriba |

Los "5 tipos de error" de la rúbrica quedan cubiertos así: **sombra** (B1), **grieta fina** (B2 y A5), **bache poco profundo / pequeño** (B2, B3), **reflejo** (A2), **tope no pintado / confusión de relieve** (A4), **oclusión**: no se observó un caso claro en las galerías (lo declaramos en lugar de inventarlo).

## 4. Fuera de distribución: 51 fotos de calles de Guadalajara

### 4.1 Método
Etiquetado manual **a nivel de imagen** (`docs/ood_etiquetas.csv`): qué hay en cada foto (`bache`, `grieta`, `reductor`, `ninguno`, o `alcantarilla` = objeto que NO es daño pero se parece). No hay máscaras, así que **no se calcula IoU**: se reporta si el modelo da una alarma válida (área ≥ 0.5 % de la imagen y confianza media ≥ 0.70).
Un solo anotador (el autor); 31 fotos con daño, 15 sin daño y 5 con alcantarilla/rejilla.

### 4.2 Resultados (DeepLabV3+, umbral conf ≥ 0.70, área ≥ 0.5 %)

| Métrica | DeepLabV3+ | U-Net (baseline) |
|---|---|---|
| Falsos positivos en fotos **sin daño** | 2/15 (13 %): img9, img10 (`reductor`) | 1/15 (7 %) |
| Falsos positivos en **alcantarillas/rejillas** | **3/5 (60 %)**: img30, 36 (`reductor`), img31 (`piel_cocodrilo`) | 4/5 (80 %) |
| Fotos **con daño** donde se detecta alguna clase esperada | **8/31 (25.8 %)** | 7/31 (22.6 %) |
| — bache | 7/19 (37 %): img2, 11, 13, 33, 40, 44, 50 | 5/19 |
| — reductor | 1/7 (14 %): img19 | 2/7 |
| — grieta | 0/5 | 0/5 |

Diferencias de 1–2 fotos entre modelos no son significativas con 51 fotos.

Errores por tipo (DeepLabV3+):

| # | Imágenes | Tipo de error | Qué pasó | Hipótesis de causa (por verificar) |
|---|---|---|---|---|
| A1 | img30, 31, 36 | **Objeto parecido (falso positivo)** | Rejillas/coladeras marcadas: img30 `reductor` 8.3 % (conf 0.93), img36 `reductor` 11.6 % (conf 0.83), img31 `piel_cocodrilo` 1.9 % (conf 0.81) | En el IRD `reductor` viene de fotos de celular de cerca; las ranuras paralelas de una rejilla se parecen al relieve de un tope |
| A2 | img15, 16, 17, 22, 27, 34, 35, 43 (8 de 19 baches, predicción vacía) | **Bache lejano / con agua / reflejo (no detectado)** | Los baches que sí se detectan son sobre todo de cerca; los de vista de calle o con agua no | Escala (el daño ocupa pocos píxeles a 512) y agua que refleja el cielo; en Dash de test solo hay 2 imágenes con bache |
| A3 | img1, 8, 42 | **Bache etiquetado, predicho como `piel_cocodrilo`** | La zona dañada se segmenta como piel de cocodrilo en lugar de bache | Parches y bordes irregulares se parecen a piel de cocodrilo (misma confusión que B4) |
| A4 | img20 (reductor→bache, 17.9 %, conf 0.87), img3 (reductor→`piel_cocodrilo` 50 %), img51 (bache→reductor) | **Confusión de relieve** | Un tope se predice como bache o como piel de cocodrilo, y un bache como tope | Lo que distingue ambos es si el relieve sube o baja; con una sola imagen 2D y textura asfáltica similar el modelo no lo ve |
| A5 | img7, 18, 24, 37, 47 | **Grieta fina (no detectada)** | Ninguna alarma válida. Solo img37 tiene una detección (transversal, 0.19 % del área, conf 0.85), por debajo del área mínima | Las grietas finas se pierden al reducir a 512 px; bajar el umbral de área recupera como máximo 1 de 5 |
| A6 | img9, img10 (sin daño) | **Textura confundida** | `reductor` en fotos sin daño (img10: 2.7 %, conf 0.71, apenas sobre el umbral; img9: 0.7 %, conf 0.81) | El modelo no aprendió a ignorar lo que no es calle; el IRD casi no tiene banquetas ni otros fondos urbanos |
| A7 | img4, 5, 6, 23 | **Tope no detectado** | Predicción vacía en 4 de 7 fotos de `reductor` | Topes pintados o de poco relieve sin el aspecto de los del IRD (fotos de celular de cerca) |

img3 (adoquín con "TOPE" pintado) detecta `reductor` pero con conf 0.65 y solo 2.4 %, mientras marca ~50 % del área como `piel_cocodrilo`; **no cuenta como acierto** y se reporta aquí por separado.

### 4.3 ¿Ayuda cambiar los umbrales? (barrido en `eval/ood_deeplabv3plus_barrido_umbrales.csv`)

| conf mínima | área mínima | Acierto con daño | FP sin daño | FP alcantarillas |
|---|---|---|---|---|
| 0.5 | 0.5 % | 0.29 | 0.13 | 0.80 |
| 0.7 (actual) | 0.5 % | 0.26 | 0.13 | 0.60 |
| 0.7 | 2.0 % | 0.16 | 0.07 | 0.40 |
| 0.9 | 0.5 % | 0.06 | 0.00 | 0.20 |

Conclusión: **ningún umbral da un balance útil**. Con conf 0.9 casi desaparecen los falsos positivos (0 % sin daño, 20 % alcantarillas), pero el acierto cae a 6 %; con el umbral actual se acierta ~1 de cada 4 fotos con daño y se equivoca en más de la mitad de las alcantarillas. Mantener conf ≥ 0.70 (requisito del proyecto) y tratar la salida como **herramienta de priorización con revisión humana**.

## 5. Mitigaciones propuestas (de mayor a menor impacto esperado; no se implementaron)
1. **Datos locales:** etiquetar con máscara 20–30 fotos de Guadalajara (CVAT) y afinar el modelo; es la mejora más directa contra el cambio de dominio.
2. **Negativos difíciles:** añadir como fondo (máscara toda en 0) fotos de alcantarillas, rejillas, banquetas y adoquín. Reservar otra mitad de las fotos solo para evaluar.
3. **Resolución / escala:** entrenar a mayor resolución o con aumento de zoom para daño pequeño (cuesta FPS; hay que medirlo).
4. **Más datos del IRD:** subir `--fraction` por encima de 0.25 (hoy se usa 1/4 por tiempo de cómputo).
5. **En la app (Fase 5):** exigir persistencia (la misma clase en ≥ N cuadros consecutivos) y área mínima por clase antes de registrar un punto; no registrar `reductor` automáticamente sin revisión, dado que 3 de 5 alcantarillas (DeepLabV3+; 4 de 5 con U-Net) se marcaron como daño.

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
- Las secciones 2–4 corresponden a DeepLabV3+; los resultados de U-Net quedan como baseline en `eval/*_unet_*`.

## 7. Limitaciones de este análisis
- Evaluación fuera de distribución **a nivel de imagen**, sin máscaras; un solo anotador.
- Test pequeño por clase y por fuente (Dash: 2 imágenes con bache; `reductor` solo en Mobile).
- Las hipótesis de causa **no se probaron con experimentos de ablación**; son explicaciones consistentes con la evidencia, no demostraciones.
- El modelo se eligió con validación; test se usó una sola vez para reportar.
