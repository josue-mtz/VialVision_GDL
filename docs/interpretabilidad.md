# Interpretabilidad — ¿en qué se fija el modelo?

**Método: sensibilidad a la oclusión.** Se tapa con un parche gris de 48×48 px (de la imagen reducida a 512×288) cada ventana de la imagen, con paso de 24 px, y se vuelve a correr el modelo final. La *importancia* de un píxel es cuánta de la confianza de la clase explicada (en la región que el modelo había marcado) se pierde cuando se tapa una ventana que lo contiene (promedio de las ventanas que lo cubren). No usa gradientes, así que sirve para el modelo exportado a ONNX que corre la app.

**Cómo leer las figuras:** a la derecha de la predicción, el mapa de calor muestra la importancia (rojo = tapar esa zona baja mucho la confianza). La *concentración* compara la fracción de importancia que cae sobre la región del daño con la fracción de imagen que esa región ocupa: ×1 = el modelo mira tanto el daño como lo haría al azar; >×1 = se apoya más en el daño que en el contexto; <×1 = se apoya más en el contexto (carril, bordes, sombras).

**Región de referencia:** la máscara real si la imagen tiene máscara; si no, la región predicha (en ese caso mide dónde mira para decidir, no si acierta).

## Resultados

| Imagen | Contexto | Clase explicada | Confianza | Referencia | Importancia dentro de la región | Área de la región | Concentración |
|---|---|---|---|---|---|---|---|
| Mobile_0233.jpg | real: grieta_longitudinal | piel_cocodrilo | 0.91 | real | 0.21 | 0.28 | ×0.8 |
| Mobile_0056.jpg | real: grieta_transversal | grieta_transversal | 0.87 | real | 0.07 | 0.02 | ×2.7 |
| Mobile_0295.jpg | real: piel_cocodrilo | piel_cocodrilo | 0.96 | real | 0.92 | 0.95 | ×1.0 |
| Mobile_0688.jpg | real: bache | bache | 0.96 | real | 0.44 | 0.35 | ×1.3 |
| Mobile_1052.jpg | real: reductor | reductor | 0.98 | real | 0.56 | 0.27 | ×2.1 |

En **3 de 5** casos explicados la concentración fue mayor a ×1 (mediana ×1.3).

## Figuras

![Mobile_0233.jpg](figuras/interpretabilidad_01_Mobile_0233.png)
*Mobile_0233.jpg — real: grieta_longitudinal*

![Mobile_0056.jpg](figuras/interpretabilidad_02_Mobile_0056.png)
*Mobile_0056.jpg — real: grieta_transversal*

![Mobile_0295.jpg](figuras/interpretabilidad_03_Mobile_0295.png)
*Mobile_0295.jpg — real: piel_cocodrilo*

![Mobile_0688.jpg](figuras/interpretabilidad_04_Mobile_0688.png)
*Mobile_0688.jpg — real: bache*

![Mobile_1052.jpg](figuras/interpretabilidad_05_Mobile_1052.png)
*Mobile_1052.jpg — real: reductor*

![Dash_0216.jpg](figuras/interpretabilidad_06_Dash_0216.png)
*Dash_0216.jpg — sin daño* (el modelo no marcó daño con área suficiente)

## Qué se puede y qué no se puede concluir
- Es una explicación **local** (por imagen) y aproximada: depende del tamaño del parche y del color de relleno.
- Muestra en qué zonas se apoya el modelo, **no** prueba que su razonamiento sea correcto: un modelo puede acertar mirando el contexto equivocado.
- Se usan pocas imágenes (una por clase); sirve para auditar casos concretos, no para generalizar a toda la ciudad.
- Úsese junto con `docs/analisis_errores.md` (errores típicos: rejillas confundidas con reductores, sombras, grietas finas).
