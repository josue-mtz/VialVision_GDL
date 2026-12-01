# Datasheet — VialVision GDL

Autor: Josué Uriel Martínez Ruíz (código 219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara

## IRD-Dataset (entrenamiento principal)
- Fuente: Zenodo, DOI [10.5281/zenodo.21370736](https://doi.org/10.5281/zenodo.21370736). Licencia: **Creative Commons Attribution 4.0 International (CC BY 4.0)**, según los metadatos de Zenodo y el `LICENSE.txt` del dataset. Requiere atribución a sus autores y enlazar la licencia; ver [texto de la licencia](https://creativecommons.org/licenses/by/4.0/). En este proyecto no se redistribuyen las imágenes; el repositorio contiene únicamente el manifiesto y las particiones.
- **Dominio real:** calles de Bagdad, Irak (no México). Fuentes: Dashcam, Drone, Mobile.
  Es una limitación de dominio conocida; se mide en Fase 3 con fotos de Guadalajara (OOD).
- Imágenes usadas: 1088 = 25% del dataset (submuestreo estratificado por fuente y has_mask, seed=42, por limitaciones de tiempo/cómputo; manifiesto oficial: 4,352; con máscara: 988;
  sin máscara = fondo puro: 100)
- Clases (6, ids de máscara): 0=background, 1=grieta_longitudinal, 2=grieta_transversal, 3=piel_cocodrilo, 4=bache, 5=reductor
- Anotaciones usadas: VOC `SegmentationClass`, convertidas a PNG indexado con `labelmap.txt`.

## Particiones (seed=42)
| source   |   test |   train |   val |
|:---------|-------:|--------:|------:|
| Dash     |     38 |     175 |    38 |
| Drone    |     82 |     377 |    82 |
| Mobile   |     45 |     206 |    45 |

**Anti-fuga:** las imágenes se agrupan por celda geográfica de ~200 m (GPS del manifiesto)
y cada grupo completo va a un solo split. Así, fotos casi idénticas de un mismo tramo
nunca están en train y test a la vez. Lista completa en `data/splits.csv`.
Test no se usa para elegir hiperparámetros.

## Distribución de clases (train)
| Clase | % píxeles | Imágenes que la contienen (todos los splits) | Peso sugerido en la loss |
|---|---|---|---|
| background | 87.93 % | 1088 | 1.559 |
| grieta_longitudinal | 0.30 % | 334 | 44.052 |
| grieta_transversal | 0.27 % | 272 | 44.488 |
| piel_cocodrilo | 8.41 % | 363 | 10.101 |
| bache | 1.31 % | 184 | 30.738 |
| reductor | 1.79 % | 108 | 26.893 |

Estrategia ante desbalance: pesos de clase `1/ln(1.02+freq)` (`docs/class_weights.json`),
augmentation, y reportar IoU por clase (nunca solo accuracy).

## Por qué se eligió este conjunto (selección justificada)
- **Encaja con la tarea:** el IRD trae **máscaras por píxel** de las mismas 6 clases del proyecto (fondo, grieta longitudinal, grieta transversal, piel de cocodrilo, bache y reductor), lo que permite medir IoU y calcular el área del daño.
- **Encaja con el usuario:** una de sus tres fuentes es **cámara en vehículo (Dash)**, parecida a la del vehículo municipal que usaría el sistema; las otras dos (Drone y celular) aportan variedad de escala y ángulo.
- **Tamaño manejable:** 4,352 imágenes en total (se usa 1/4 = 1,088 por límites de cómputo gratuito).
- **Alternativas revisadas:** CONCORNET2023 es mexicano pero de corrosión en concreto (no tiene estas clases ni baches), por eso no se usó para entrenar.
- **Límite que se declara:** las imágenes son de Bagdad, no de Guadalajara. Para medir ese cambio de dominio se capturaron 51 fotos propias de Guadalajara (conjunto fuera de distribución, más abajo).
- **Licencia y uso:** ver arriba (Zenodo). No se redistribuyen imágenes.

## Origen y proceso de etiquetado
- **Origen de las imágenes:** capturas en calles de Bagdad con tres tipos de cámara (Dash, Drone, Mobile) y GPS por imagen (`data/ird_manifest.csv`).
- **Etiquetado:** las máscaras vienen con el dataset (formato VOC `SegmentationClass`, `labelmap.txt`); el proceso de anotación original lo describen sus autores en la publicación del dataset y aquí no se modificó. En este proyecto **solo se convirtieron** a PNG indexado (`src/prepare_data.py`).
- **Control de calidad propio:** revisión manual de 20 máscaras (sección siguiente): 0 incorrectas, 8 parciales, error estimado 20 %.
- **Sin datos personales identificables propios:** las imágenes del IRD no se redistribuyen; las 51 fotos de Guadalajara no se publican (carpeta `fotos/` ignorada por git).

## Representación por subgrupo (fuente de captura)
| Fuente | Imágenes usadas | % del total | Train / Val / Test | Con máscara | Clases presentes en test (imágenes) |
|---|---|---|---|---|---|
| Dash (cámara en vehículo) | 251 | 23.1 % | 175 / 38 / 38 | 80 % | grieta long. 24 · transv. 15 · piel 5 · bache 2 · reductor 0 |
| Drone | 541 | 49.7 % | 377 / 82 / 82 | 95 % | grieta long. 1 · transv. 5 · piel 70 · bache 11 · reductor 0 |
| Mobile (celular) | 296 | 27.2 % | 206 / 45 / 45 | 92 % | grieta long. 8 · transv. 13 · piel 14 · bache 10 · reductor 9 |

**Lectura:** *reductor* solo existe en Mobile; en Drone domina la piel de cocodrilo; Dash (la más parecida a la aplicación) tiene pocos baches. El rendimiento por subgrupo está en `eval/auditoria_subgrupos.ipynb` (mIoU de daños en test: Mobile 0.58, Dash 0.34, Drone 0.27).

## Revisión manual de etiquetas
- Revisadas: 20  | mal: 0  | parciales: 8
- Tasa de error estimada: **20.0 %** (mal = 1, parcial = 0.5)
- Figura revisada: `docs/revision_etiquetas.png`

## CONCORNET2023 (solo prueba fuera de distribución, no entrena)
- Dataset mexicano (U. Michoacana), 790 imágenes, corrosión en concreto; formato YOLO bbox.
- Limitación: no tiene baches ni las mismas clases; sirve para robustez de textura.

## Conjunto fuera de distribución: fotos de Guadalajara (añadido en Fase 3)
- **Qué es:** 51 fotos recabadas de las redes sociales, estas fotos son de calles de Guadalajara (`docs/ood_etiquetas.csv`): 31 con daño (19 con bache, 7 con reductor, 5 con grieta), 15 sin daño y 5 con alcantarilla/rejilla (distractor).
- **Etiquetado:** a nivel de imagen (¿qué clase de daño aparece?), por una sola persona; **sin máscaras**, por eso solo sirve para medir aciertos y falsas alarmas, no IoU.
- **Uso:** exclusivamente evaluación; nunca entra al entrenamiento ni a la elección de hiperparámetros.
- **Privacidad:** las fotos originales **no** se publican en el repo (carpeta `fotos/` ignorada). Antes de compartirlas, revisar que no aparezcan rostros ni placas legibles. Nota: estuvieron brevemente versionadas en el historial de git del repositorio público; si contienen personas o placas, reescribir el historial o hacer el repositorio privado.
- **Limitación:** 51 fotos es una muestra pequeña; los porcentajes tienen mucha incertidumbre (p. ej. 8/31 ≈ 26 %, intervalo amplio).

## Nota de versión (modelo final)
El modelo final usa entrada de **288×512** (no 512×512). Las imágenes y máscaras del IRD se redimensionan a ese tamaño en entrenamiento; las métricas del test se calculan a esa resolución (máscaras reducidas con vecino más cercano). Sin cambios en los splits.

## Mantenimiento y limitaciones del dataset
- Origen: Bagdad (Irak). Pavimento, señalización, vehículos y entorno difieren de Guadalajara (cambio de dominio documentado en `MODEL_CARD.md`).
- Error de etiquetas estimado: 20 %; un solo anotador revisó la muestra.
- Se usa 1/4 del dataset por cómputo.
- Licencia: revisar la del IRD-Dataset en Zenodo antes de uso comercial. Cita: DOI 10.5281/zenodo.21370736.
