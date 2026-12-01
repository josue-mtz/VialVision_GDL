# Costos — VialVision GDL

> **Importante:** los rangos de la sección 2 y 3 son **estimaciones de orden de magnitud en pesos mexicanos (MXN), sin cotización**.
> Hay que cotizarlos antes de presentarlos como presupuesto. Lo único medido es el rendimiento en la laptop de la demo (Intel Core i7-10610U, 32 GB).

## 1. Costo de desarrollo (ya incurrido)
| Concepto | Costo | Nota |
|---|---|---|
| Cómputo de entrenamiento | **$0** | Google Colab gratuito con GPU T4 (cuota limitada; se rotó entre cuentas). Cada entrenamiento ≈ 10–25 min |
| Datos | **$0** | IRD-Dataset en Zenodo (descarga abierta; revisar su licencia antes de uso comercial) |
| Software | **$0** | Python, PyTorch, ONNX Runtime, OpenCV, mapa propio en HTML: código abierto |
| Almacenamiento | **$0** | Google Drive (cuenta de 400 GB ya existente) y GitHub gratuito |
| Equipo de cómputo local | ya disponible | Laptop del autor (Intel Core i7-10610U, 32 GB) |
| Tiempo de trabajo | no se monetiza | Es el principal costo real de un proyecto estudiantil; no se incluye en la comparación |

## 2. Costo de despliegue por vehículo (estimado)
El sistema corre **sin GPU** en una CPU de laptop: 13 FPS sostenidos con la entrada de 288×512 en el equipo medido.

| Concepto | Escenario A: usar un equipo que ya existe | Escenario B: equipo dedicado nuevo |
|---|---|---|
| Computadora (CPU equivalente o mejor a i7-10610U) | $0 | $10,000 – $18,000 |
| Cámara USB 1080p o dashcam con salida de video | $600 – $3,000 | $600 – $3,000 |
| Módulo GPS USB (NMEA) | $400 – $1,000 | $400 – $1,000 |
| Soporte, cables y adaptador/inversor 12 V | $400 – $1,500 | $400 – $1,500 |
| Almacenamiento externo para registros | $0 – $800 | $500 – $800 |
| **Total aproximado por vehículo** | **$1,400 – $6,300** | **$11,900 – $24,300** |

**Advertencia:** cualquier equipo más barato o con menos potencia (mini-PC de baja gama, placa tipo Raspberry Pi) debe medirse con `python src/bench_onnx.py` y `python app/run.py --benchmark` **antes de comprarlo**. No se probó otro hardware.

## 3. Costos recurrentes (por año, estimados)
| Concepto | Estimación | Nota |
|---|---|---|
| Revisión humana de los registros | depende del número de puntos por km | Es el costo principal de operar: cada punto, sobre todo `reductor`, se confirma antes de actuar (ver fórmula de la sección 4) |
| Mantenimiento y actualización del modelo | 1–2 sesiones de reentrenamiento/año en Colab (≈ $0 a $250 MXN/mes si se usa plan de pago) | Re-etiquetar fotos locales cuesta horas de persona |
| Dashboard | $0 | Servidor local de Python (`dashboard/servidor.py`) y una página HTML; no requiere hosting ni licencias |
| Conectividad | $0 – bajo | La detección funciona sin internet; el mapa base de OpenStreetMap necesita red (hay modo sin internet) |
| Electricidad | despreciable | Alimentación del vehículo |
| Reposición de hardware | 15–25 % del costo de hardware/año | Vibración, calor y polvo en vehículo |

## 4. Comparación con la alternativa actual (cualitativa)
Hoy la detección depende de reportes ciudadanos e inspecciones visuales esporádicas. El sistema no sustituye la inspección: **la prioriza**.
El ahorro posible está en (a) recorrer sin personal adicional dedicado a levantar datos, (b) tener un mapa actualizado y (c) enviar cuadrillas con la ubicación.
Con la calidad actual (8 de 31 fotos con daño detectadas en Guadalajara; 4 de 5 alcantarillas marcadas como tope) **no se puede afirmar un ahorro**: primero haría falta una prueba piloto con datos locales. Una fórmula para estimarlo con datos reales del municipio:

`costo por km revisado = (hardware anual + horas de revisión × costo/hora + mantenimiento) / km recorridos al año`

y compararlo con el costo por km de la inspección actual. Ninguno de los dos términos está medido todavía.

## 5. Escalamiento
Costo de hardware ≈ N vehículos × costo por vehículo; la revisión humana crece con el número de registros (no con el de vehículos): conviene medir cuántos puntos por km salen antes de dimensionar el equipo de revisión.
