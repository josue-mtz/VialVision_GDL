# Análisis de errores — VialVision GDL (Fase 3 y 4)

**Modelo analizado:** DeepLabV3+ + MobileNetV2 a **288×512**, el modelo final de la app (sección 6). Se entrenó con las mismas particiones, semilla y loss que los demás; solo cambia la resolución de entrada (por velocidad en la laptop de la demo).
Se comparan, donde cambia la conclusión, con el mismo modelo a 512×512 y con el baseline U-Net.
**Evidencia (modelo final):** `eval/errores_deeplabv3plus_288x512_test.csv`, `eval/errores_deeplabv3plus_288x512_test_peores.png`, `eval/errores_deeplabv3plus_288x512_test_falsos_pos.png`, `eval/subgrupos_deeplabv3plus_288x512_test.csv`,
`eval/ood_deeplabv3plus_288x512.csv`, `eval/ood_deeplabv3plus_288x512_hoja.png`, `eval/ood_deeplabv3plus_288x512_resumen.json`, `eval/ood_deeplabv3plus_288x512_barrido_umbrales.csv`. (Los archivos `*_deeplabv3plus_*` sin sufijo son los de 512×512 y `*_unet_*` los del baseline.)

## 1. Resumen
1. **Dentro de distribución** (test del IRD) el modelo rinde razonablemente: mIoU de daños 0.548 (grieta long. 0.44, grieta transv. 0.44, piel de cocodrilo 0.65, bache 0.43, reductor 0.78). Prácticamente **no inventa daño**: en las 10 imágenes de test sin daño, el falso daño fue 0.00 % del área.
2. **Fuera de distribución** (51 fotos de Guadalajara) el rendimiento cae: solo **8 de 31** fotos con daño acertaron alguna clase esperada (bache 6/19, reductor 2/7, grieta 0/5), **4 de 5** alcantarillas/rejillas se marcaron como `reductor` y **1 de 15** fotos sin daño dio falsa alarma. Es la limitación principal del sistema. Con 512×512 (8/31; 3/5 y 2/15) y con U-Net (7/31; 4/5 y 1/15) el resultado es casi igual: **el problema es de datos/dominio, no de la arquitectura ni de la resolución**.
3. Causas más probables: **cambio de dominio** (entrenado con calles de Bagdad; en test solo aparece `reductor` en la fuente Mobile) y **escala del daño** (pequeño y lejano falla; de cerca funciona). Son hipótesis, no se probaron con ablaciones.
4. **Costo de bajar la resolución:** más imágenes de test con IoU = 0 (25 contra 17 a 512×512, 21 de ellas de Drone), sobre todo por confusión `piel_cocodrilo` → `bache` (sección 3, B4).
5. **Mover los umbrales no lo arregla** (sección 4.3): subir la confianza quita los aciertos antes que los falsos positivos.

## 2. Auditoría por subgrupos (fuente de captura, test)

| Fuente | Imágenes | IoU grieta long. | IoU grieta transv. | IoU piel cocodrilo | IoU bache | IoU reductor | mIoU daños |
|---|---|---|---|---|---|---|---|
| Dash (cámara en vehículo) | 38 | 0.47 | 0.45 | 0.43 | **0.00** | — | 0.34 |
| Drone | 82 | 0.31 | 0.40 | 0.49 | 0.17 | — | 0.27 |
| Mobile | 45 | 0.39 | 0.46 | 0.79 | 0.49 | 0.79 | 0.58 |

- Mobile rinde mucho mejor que Dash y Drone. **Dash es la cámara más parecida al uso real (vehículo municipal) y es de las peores**, sobre todo en bache (0.00).
- **Cuidado con el soporte:** en el test de Dash solo hay **2 imágenes con bache**, así que ese 0.00 es frágil (tendencia, no medición precisa). En test, `reductor` solo aparece en Mobile (0 imágenes en Dash y Drone), por eso su IoU de 0.79 viene únicamente de fotos de celular de cerca.
- Frente a 512×512 (Dash 0.35, Drone 0.26, Mobile 0.63), la resolución menor cuesta sobre todo en **Mobile** (bache 0.62 → 0.49); Dash casi no cambia y Drone sube un poco (grieta longitudinal 0.17 → 0.31), diferencias que con tan pocas imágenes por fuente no se interpretan como mejora.
- Hipótesis: Dash y Drone muestran el daño pequeño y lejano (se pierde detalle); Mobile lo muestra de cerca.

## 3. Errores dentro de distribución (test del IRD)

25 de las 155 imágenes de test con daño tienen IoU = 0 (Dash 4, Drone 21, Mobile 0); a 512×512 eran 17 (16 de ellas también fallan aquí). Casos representativos (galería `errores_deeplabv3plus_288x512_test_peores.png`; porcentajes = % del área de la imagen, del CSV de errores):

| # | Imagen | Tipo de error | Qué pasó (evidencia) | Hipótesis de causa |
|---|---|---|---|---|
| B1 | Dash_0248, Dash_0251 | **Sombra / bajo contraste, daño grande no detectado** | Dash_0248: etiqueta `piel_cocodrilo` 5.3 %, predicción vacía. Dash_0251: `piel_cocodrilo` 6.1 % + grieta long. 0.4 %; el modelo solo marca grieta transversal 0.04 % | La sombra o el bajo contraste cubren la textura que define la clase; el polígono etiquetado es grueso y puede no corresponder a una textura visible |
| B2 | Dash_0330, Dash_0078 | **Grieta fina + bache pequeño perdido** | Dash_0330: etiqueta `bache` 0.40 %; el modelo marca `grieta_longitudinal` 0.96 %. Dash_0078: `bache` 0.07 %; el modelo marca grietas (0.17 % long., 1.6 % transv.) | Baches pequeños y lejanos que se pierden al reducir la imagen; el modelo responde a grietas que la anotación no incluye (etiqueta incompleta, no solo error del modelo) |
| B3 | Drone_0297, 0299, 0322, 0344, 0358, 0388, 0398, 0403, 0468, 0503 | **Daño pequeño no detectado (vista de dron)** | Etiquetas `piel_cocodrilo` (0.16–3.9 %) y `bache`; predicción vacía en las diez | Objetos pequeños y textura poco distintiva desde arriba; al reducir a 288×512 quedan pocos píxeles. Varias ocupan 2–4 %, así que no es solo tamaño |
| B4 | Drone_0241, 0290, 0294, 0300, 0346, 0347, 0357, 0369, 0394, 0409 | **Confusión `piel_cocodrilo` ↔ `bache`** | Etiqueta `piel_cocodrilo` (0.6–4.1 %); el modelo predice `bache` (0.17–1.2 %) en esas zonas. A 512×512 eran 3 imágenes; ahora 10 | Los parches redondos son ambiguos en vista cenital: lo que distingue un bache de la piel de cocodrilo es el patrón fino de grietas y la profundidad. Con menos resolución el patrón se pierde y queda solo la mancha (hipótesis apoyada en que el único cambio entre modelos es la resolución) |

Los "5 tipos de error" de la rúbrica quedan cubiertos así: **sombra** (B1), **grieta fina** (B2 y A5), **bache poco profundo / pequeño** (B2, B3), **reflejo** (A2), **tope no pintado / confusión de relieve** (A4), **oclusión**: no se observó un caso claro en las galerías (lo declaramos en lugar de inventarlo).

## 4. Fuera de distribución: 51 fotos de calles de Guadalajara

### 4.1 Método
Etiquetado manual **a nivel de imagen** (`docs/ood_etiquetas.csv`): qué hay en cada foto (`bache`, `grieta`, `reductor`, `ninguno`, o `alcantarilla` = objeto que NO es daño pero se parece). No hay máscaras, así que **no se calcula IoU**: se reporta si el modelo da una alarma válida (área ≥ 0.5 % de la imagen y confianza media ≥ 0.70).
Un solo anotador (el autor); 31 fotos con daño, 15 sin daño y 5 con alcantarilla/rejilla.

### 4.2 Resultados (modelo final 288×512, umbral conf ≥ 0.70, área ≥ 0.5 %)

| Métrica | 288×512 (final) | 512×512 | U-Net (baseline) |
|---|---|---|---|
| Falsos positivos en fotos **sin daño** | 1/15 (7 %): img46 | 2/15 | 1/15 |
| Falsos positivos en **alcantarillas/rejillas** | **4/5 (80 %)**: img30, 31, 36, 45 (`reductor`) | 3/5 | 4/5 |
| Fotos **con daño** donde se detecta alguna clase esperada | **8/31 (25.8 %)** | 8/31 | 7/31 |
| — bache | 6/19 (32 %): img2, 11, 13, 33, 40, 50 | 7/19 | 5/19 |
| — reductor | 2/7 (29 %): img6, img19 | 1/7 | 2/7 |
| — grieta | 0/5 | 0/5 | 0/5 |

Diferencias de 1–2 fotos entre modelos no son significativas con 51 fotos.

Errores por tipo (modelo final):

| # | Imágenes | Tipo de error | Qué pasó | Hipótesis de causa (por verificar) |
|---|---|---|---|---|
| A1 | img30, 31, 36, 45 | **Objeto parecido (falso positivo)** | Rejillas/coladeras marcadas `reductor`: 8.7 %, 4.4 %, 4.8 % y 15.7 % del área, conf 0.77–0.85 | En el IRD `reductor` viene de fotos de celular de cerca; las ranuras paralelas de una rejilla se parecen al relieve de un tope |
| A2 | img16, 17, 22, 27, 35, 43, 44 (7 de 19 baches, predicción vacía) | **Bache lejano / con agua / reflejo (no detectado)** | Los baches que sí se detectan son sobre todo de cerca; los de vista de calle o con agua no | Escala (el daño ocupa pocos píxeles) y agua que refleja el cielo; en Dash de test solo hay 2 imágenes con bache |
| A3 | img1, 8, 34, 42 | **Bache etiquetado, predicho como `piel_cocodrilo`** | La zona dañada se segmenta como piel de cocodrilo (3–16 % del área) en lugar de bache | Parches y bordes irregulares se parecen a piel de cocodrilo (misma confusión que B4) |
| A4 | img20, 23 (reductor→bache), img15, 51 (bache→reductor), img3 (reductor→`piel_cocodrilo` 45 %, conf 0.94) | **Confusión de relieve** | Un tope se predice como bache o como piel de cocodrilo, y un bache como tope | Lo que distingue ambos es si el relieve sube o baja; con una sola imagen 2D y textura asfáltica similar el modelo no lo ve |
| A5 | img7, 18, 24, 37, 47 | **Grieta fina (no detectada)** | Ninguna alarma válida de grieta. img7 se marca como `reductor` (3.4 %) e img37 como `piel_cocodrilo` (1.4 %) | Las grietas finas se pierden al reducir la imagen; el modelo las confunde con texturas de otras clases |
| A6 | img46 (sin daño) | **Textura confundida** | `piel_cocodrilo` 1.8 % (conf 0.77) y `reductor` 3.3 % (conf 0.80) en una foto sin daño | El modelo no aprendió a ignorar lo que no es calle; el IRD casi no tiene banquetas ni otros fondos urbanos |
| A7 | img4, img5 | **Tope no detectado** | Predicción vacía en 2 de 7 fotos de `reductor` | Topes pintados o de poco relieve sin el aspecto de los del IRD (fotos de celular de cerca) |

### 4.3 ¿Ayuda cambiar los umbrales? (barrido en `eval/ood_deeplabv3plus_288x512_barrido_umbrales.csv`)

| conf mínima | área mínima | Acierto con daño | FP sin daño | FP alcantarillas |
|---|---|---|---|---|
| 0.5 | 0.5 % | 0.29 | 0.20 | 0.80 |
| 0.7 (actual) | 0.5 % | 0.26 | 0.07 | 0.80 |
| 0.7 | 2.0 % | 0.19 | 0.07 | 0.80 |
| 0.8 | 0.5 % | 0.13 | 0.07 | 0.60 |
| 0.9 | 0.5 % | 0.00 | 0.00 | 0.00 |

Conclusión: **ningún umbral da un balance útil**. Subir la confianza a 0.8 baja los aciertos a la mitad y los falsos positivos en alcantarillas apenas (0.8 → 0.6); con 0.9 no queda ninguna detección. Subir el área mínima tampoco ayuda con las alcantarillas (marcan 4–16 % del área, a diferencia del modelo de 512×512, donde un área de 2 % sí las reducía). Mantener conf ≥ 0.70 (requisito del proyecto) y tratar la salida como **herramienta de priorización con revisión humana**.

## 5. Mitigaciones propuestas (de mayor a menor impacto esperado; no se implementaron)
1. **Datos locales:** etiquetar con máscara 20–30 fotos de Guadalajara (CVAT) y afinar el modelo; es la mejora más directa contra el cambio de dominio.
2. **Negativos difíciles:** añadir como fondo (máscara toda en 0) fotos de alcantarillas, rejillas, banquetas y adoquín. Reservar otra mitad de las fotos solo para evaluar.
3. **Resolución / escala:** entrenar a mayor resolución o con aumento de zoom para daño pequeño (cuesta FPS; hay que medirlo).
4. **Más datos del IRD:** subir `--fraction` por encima de 0.25 (hoy se usa 1/4 por tiempo de cómputo).
5. **En la app (Fase 5):** exigir persistencia (la misma clase en ≥ N cuadros consecutivos) y área mínima por clase antes de registrar un punto; no registrar `reductor` automáticamente sin revisión, dado que 4 de 5 alcantarillas se marcaron como daño.

## 6. Decisión del modelo
Resumen de las tres opciones (mismas particiones, semilla y loss; latencia medida en la laptop de la demo con ONNX Runtime, CPU, batch 1):

| modelo | entrada | mIoU daños val | mIoU daños test | laptop, solo modelo | FPS en la app (sostenido) |
|---|---|---|---|---|---|
| U-Net mobilenet_v2 | 512×512 | 0.637 | 0.592 | 225.8 ms (4.4 FPS) | no llega |
| DeepLabV3+ mobilenet_v2 | 512×512 | 0.615 | 0.586 | 71.9 ms en frío, 117–130 ms tras unos minutos | 8.7 (mejor ajuste de hilos) |
| **DeepLabV3+ mobilenet_v2** | **288×512** | **0.612** | **0.548** | ~59 ms en la app | **13.0** |

Laptop: Intel Core i7-10610U @ 1.80 GHz, 32 GB, Windows 11, onnxruntime 1.32.0 (`docs/fase4_rendimiento.md`).

- **Modelo elegido: DeepLabV3+ (mobilenet_v2) con entrada 288×512.**
- **Por qué:** la rúbrica pide ≥ 10 FPS en el hardware de la demo. U-Net (4.4 FPS) no llega. DeepLabV3+ a 512×512 llegó a 13.9 FPS en una medición en frío, pero la CPU (15 W) baja su frecuencia al calentarse (75.9, 93.9, 117.3 y 129.9 ms en cuatro corridas seguidas de `bench_onnx.py`) y la app sostiene solo 8.7 FPS. A 288×512 la app sostiene **13.0 FPS** (1500 cuadros, latencia media 79.7 ms) y 12.96 con ventana.
- **Costo:** −0.038 de mIoU de daños en test frente a 512×512 (en validación, −0.003), y más imágenes con IoU = 0 en Drone (sección 3, B4). En fuera de distribución no hay diferencia apreciable (8/31 en ambos). Es el precio de cumplir el tiempo real.
- **Salvedad:** el 288×512 se eligió por velocidad con la validación a la vista; test se usó una vez para reportar.

## 7. Limitaciones de este análisis
- Evaluación fuera de distribución **a nivel de imagen**, sin máscaras; un solo anotador.
- Test pequeño por clase y por fuente (Dash: 2 imágenes con bache; `reductor` solo en Mobile).
- Las hipótesis de causa **no se probaron con experimentos de ablación**; son explicaciones consistentes con la evidencia, no demostraciones.
- El modelo se eligió con validación; test se usó una sola vez para reportar.
