---
title: "Caso del sector — Mantenimiento vial municipal"
---
Josué Uriel Martínez Ruíz (código 219872726) · Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara · Proyecto VialVision GDL

## 1. Sector y problema
**Sector:** servicios públicos municipales, en particular el **mantenimiento de la vía pública** (bacheo y rehabilitación de pavimento) en Guadalajara.
**Problema:** los baches, grietas y piel de cocodrilo en el pavimento causan daños a vehículos, riesgo de accidentes para motociclistas y ciclistas, y un deterioro que se encarece si no se atiende a tiempo. Antes de reparar hay que **saber dónde está el daño y de qué tipo**. Ese levantamiento depende, en general, de reportes ciudadanos y recorridos de inspección manuales (esta descripción del proceso actual es una hipótesis de trabajo que debe validarse con el área responsable).

## 2. Usuarios y decisiones
| Usuario | Qué necesita | Decisión que apoya el sistema |
|---|---|---|
| Personal de inspección / mantenimiento vial | Una lista con ubicación, tipo y foto de los daños de un recorrido | A qué puntos enviar una cuadrilla y en qué orden revisar |
| Conductor o acompañante del vehículo municipal | Que el sistema funcione sin intervención durante el recorrido | Ninguna: solo graba y registra |
| Responsable de obras públicas | Un resumen por tipo de daño y un mapa | Qué zonas revisar primero (siempre con inspección en sitio) |

## 3. Cómo encaja VialVision GDL
Un vehículo municipal con una cámara recorre la ciudad; el sistema detecta y clasifica el daño en tiempo real (≥ 10 FPS en una laptop sin GPU), registra cada hallazgo con hora, ubicación, tipo, confianza y captura, y lo muestra en un mapa web. **Es una herramienta de priorización con revisión humana**, no un sustituto de la inspección.

## 4. Requisitos que se derivan del caso (y cómo se cumplieron)
| Requisito | Cómo se atendió |
|---|---|
| Funcionar en el equipo del municipio, sin servidores ni GPU | ONNX Runtime en CPU: 13.0 FPS sostenidos en una laptop i7-10610U |
| Dar ubicación aunque el GPS falle | Cadena de respaldo y campo `gps_fuente` en cada registro |
| No inundar al revisor de duplicados | Persistencia de 3 cuadros y deduplicación por clase, 15 m y 20 s |
| No actuar sobre falsas alarmas | Umbral de confianza ≥ 0.70, bandera `revisar` para `reductor`, revisión humana obligatoria |
| Proteger a las personas filmadas | Capturas opcionales, acceso restringido y plazo de conservación propuesto (`docs/informe_etico.pdf`) |

## 5. Criterios de éxito en un piloto real
- **Calidad:** proporción de puntos que la persona revisora confirma (meta por definir con el municipio) y proporción de daños conocidos que el sistema encuentra.
- **Eficiencia:** costo por km revisado frente al método actual (fórmula en `docs/costos.md`).
- **Equidad:** que el desempeño sea similar en todas las zonas y tipos de pavimento (hoy **no está medido**).

## 6. Límites del caso presentado
El modelo se entrenó con calles de **Bagdad** y se midió con 51 fotos propias de Guadalajara: detectó 8 de 31 daños y confundió 4 de 5 alcantarillas con reductores. El proyecto demuestra el flujo completo (detección, registro con ubicación y mapa) y **no está listo para operar sin datos locales ni revisión humana**. No se ha validado con personal municipal.
