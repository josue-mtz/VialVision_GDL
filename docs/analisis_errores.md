# Análisis de errores — VialVision GDL (Fase 3)

Modelo analizado: **(escribe el ganador)** · Evidencia: `eval/errores_*_peores.png`, `eval/errores_*_falsos_pos.png`,
`eval/subgrupos_*.csv`, `eval/ood_*_hoja.png`.

> Las filas de la Tabla A salen de lo que se vio en `eval/unet_samples.png` (10 fotos de Guadalajara) con la U-Net.
> Las **hipótesis son eso, hipótesis**: verifícalas mirando las galerías antes de entregar y corrige lo que no se sostenga.
> Re-ejecuta `ood_eval.py` con el modelo ganador y actualiza cifras/confianzas.

Tipos de error (rúbrica): bache poco profundo · grieta fina · tope borrado/no pintado · sombra · reflejo · oclusión
· (añade los que veas: textura confundida, cambio de escala, parche de asfalto…).

## A. Fuera de distribución (fotos de Guadalajara)

| # | Imagen | Tipo de error | Qué pasó | Hipótesis de causa | Cómo verificarla |
|---|---|---|---|---|---|
| A1 | img3 | Textura confundida (falso positivo) | 44.9 % del área marcada `piel_cocodrilo`, confianza 0.92, sobre adoquín con letras pintadas "TOPE" | El dataset (Bagdad) casi no tiene adoquín; el patrón de celdas grandes y cercanas a la cámara se parece a la piel de cocodrilo. Ojo: img9 e img10 (también adoquín) no dieron falso positivo, así que influye la escala y la pintura blanca | Probar más fotos de adoquín a distintas distancias |
| A2 | img1 | Bache con agua / reflejo (no detectado) | Los dos baches grandes llenos de agua no se segmentan como `bache`; solo ~6 % `piel_cocodrilo` en la orilla | El agua refleja el cielo y cambia la apariencia; en entrenamiento hay pocos baches inundados | Buscar baches con agua en la galería de peores de val/test |
| A3 | img2 | Cambio de escala / vista cenital | Baches vistos desde arriba: `bache` solo 0.2 % del área, confianza 0.59 | A 512×512 el detalle se pierde y el dron de IRD tiene otra altura y pavimento | Comparar IoU de la fuente Drone en `subgrupos_*.csv` |
| A4 | img4 | Tope no pintado (no detectado) | No segmenta el reductor; marca una línea fina como `grieta_longitudinal` (0.1 %, conf 0.65) | Tope de asfalto del mismo color que la calle y con sombra: sin pintura ni contraste | Revisar IoU de `reductor` por fuente y ejemplos de reductor sin pintura |
| A5 | img8 | Parches de asfalto (confusión de clase) | 13.9 % `piel_cocodrilo` sobre parches; los baches abiertos no se marcan | Bordes irregulares de parche se parecen a piel de cocodrilo; poca variedad de baches grandes | Ver si los parches aparecen como piel_cocodrilo en val/test |

## B. Dentro de distribución (test del IRD)

Rellena con 5+ casos de `eval/errores_*_peores.png` y `..._falsos_pos.png`:

| # | Imagen (stem) | Fuente | Tipo de error | Qué pasó | Hipótesis de causa |
|---|---|---|---|---|---|
| B1 | | | | | |
| B2 | | | | | |
| B3 | | | | | |
| B4 | | | | | |
| B5 | | | | | |

## C. Auditoría por subgrupos
Pega aquí `eval/subgrupos_<modelo>_test.csv` y comenta qué fuente (Dash/Drone/Mobile) rinde peor y por qué.

## D. Mitigaciones propuestas
1. **Negativos difíciles:** añadir fotos de Guadalajara sin daño (adoquín, calles limpias) como imágenes con máscara toda en 0. Separar otra mitad de las 50 fotos solo para evaluar.
2. **Más datos:** usar más del 25 % del IRD (`--fraction`) si hay tiempo.
3. **Augmentation** de escala y color (zoom, brillo/sombras) para cerrar la brecha de dominio.
4. **Reglas en la app (Fase 5):** área mínima y umbral por clase; la confianza ≥ 0.70 por sí sola no filtra el caso A1 (conf 0.92).
