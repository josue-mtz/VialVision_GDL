---
title: "Informe ético — VialVision GDL"
---
Autor: Josué Uriel Martínez Ruíz (código 219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara · v1.0-final

## 1. Qué hace el sistema y a quién afecta
Analiza video de la vía pública grabado desde un vehículo municipal y propone puntos con posible daño (baches, grietas, reductores) con su ubicación. Afecta a (a) las personas que aparecen en el video (peatones, conductores), (b) los vecinos de las calles donde se prioriza o no la reparación, y (c) el personal que revisa los puntos.

## 2. Riesgos y medidas

| Riesgo | Por qué importa | Medida en el proyecto | Pendiente |
|---|---|---|---|
| **Privacidad de personas y placas** | Las capturas y el video muestran rostros, placas y domicilios | Las capturas son opcionales (`--sin-capturas`); se guardan solo del cuadro con detección; el modelo no identifica personas | Desenfoque automático de caras y placas; retención máxima propuesta de 30 días; acceso restringido |
| **Fotos propias en repositorio público** | 51 fotos de Guadalajara estuvieron versionadas en un repo público | Ya no se rastrean (`fotos/` ignorada) y no se suben al repo | Revisar que no tengan rostros/placas; si los tienen, reescribir el historial o hacer el repo privado |
| **Sesgo de datos (cambio de dominio)** | Se entrenó con calles de Bagdad; en Guadalajara detecta 8 de 31 daños y marca 4 de 5 alcantarillas como `reductor` | Documentado en `MODEL_CARD.md`; revisión humana obligatoria; umbral de confianza ≥ 0.70 | Afinar con datos locales etiquetados |
| **Inequidad territorial** | Si una colonia tiene pavimento o entorno distinto, el modelo puede fallar más ahí y esa colonia recibiría menos atención | No se usa el sistema para asignar presupuesto; se declara como herramienta de priorización | Medir el desempeño por zona antes de cualquier uso real; cobertura de recorridos equitativa |
| **Falsos positivos** | Una cuadrilla enviada a un punto sin daño cuesta tiempo y dinero | Persistencia de 3 cuadros, eliminación de duplicados, columna `revisar` | Medir tasa de confirmación en piloto |
| **Falsos negativos** | Un daño no detectado puede causar accidentes; el sistema no debe dar confianza falsa de que "la calle está bien" | El sistema solo **agrega** puntos a revisar; la ausencia de detección no significa ausencia de daño; se advierte en README y Model Card | No usarlo como única fuente; mantener reportes ciudadanos |
| **Uso para vigilancia o fines distintos** | Una cámara con GPS en vehículos oficiales registra dónde estuvo cada vehículo y qué se ve | Solo se guarda lo necesario para el daño (clase, ubicación, hora); no se reconocen personas ni placas | Política escrita de uso permitido y auditoría de accesos |
| **Seguridad vial** | Operar la pantalla mientras se conduce distrae | La app es para revisión posterior o para un acompañante; no emite alertas al conductor | Procedimiento de operación con dos personas |
| **Ubicaciones simuladas confundidas con reales** | Un punto falso en el mapa podría enviar a alguien a un lugar equivocado | Columna `gps_fuente` en cada registro y rotulado "simulado" | Mostrar la fuente en el mapa de forma más visible |
| **Calidad de las etiquetas** | ~20 % de error estimado, un solo anotador | Se reporta como incertidumbre; métricas por clase | Segunda persona que revise |

## 3. Supervisión humana
Ninguna acción (enviar cuadrilla, sancionar, asignar recursos) debe ejecutarse solo con la salida del modelo. Una persona confirma cada punto; para `reductor` es obligatorio (80 % de falsas alarmas en rejillas en la muestra local). La persona debe poder descartar un punto y esa decisión conviene guardarse para reentrenar.

## 4. Transparencia y rendición de cuentas
- Se publican el código, la ficha de datos y la ficha del modelo con sus fallas, incluida la comparación honesta entre dentro y fuera de distribución.
- Cada registro conserva versión del modelo, fuente de video y fuente de ubicación.
- Responsable del sistema: la dependencia que lo opere; en este proyecto académico.

## 5. Datos personales y marco legal
Las imágenes de la vía pública pueden contener datos personales (rostros, placas). En México aplican las normas de protección de datos personales en posesión de sujetos obligados y de particulares y los avisos de privacidad correspondientes. **Esta sección es orientativa y no es asesoría legal**: antes de un uso real con un municipio, debe validarse con el área jurídica y la unidad de transparencia (aviso de privacidad, finalidad, plazo de conservación, permisos para grabar).

## 6. Conclusión
El proyecto es una prueba de concepto académica. Su valor ético depende de usarlo como apoyo a la decisión humana, con datos locales, con privacidad por diseño y midiendo si beneficia por igual a todas las zonas de la ciudad.
