# Guion del video de respaldo (1–2 min)

Objetivo: mostrar el flujo completo **video → detección → registro con ubicación → mapa**, para el caso de que la demo en vivo falle.

## Antes de grabar
```
pip install -r requirements-app.txt folium
python scripts/probar_fase5.py          # debe terminar en 32/32
```
Cierra programas pesados y deja la laptop enchufada (si se calienta baja los FPS). Usa un video con daños visibles (el propio grabado en Guadalajara).

## Paso a paso (grabar pantalla: Win+Alt+R o Xbox Game Bar)
1. (0:00–0:10) Mostrar la terminal y decir qué es el proyecto en una frase.
2. (0:10–1:00) Lanzar:
   ```
   python app/run.py --source mi_video.mp4 --registrar --gps sim --registro registros/demo.csv
   ```
   Señalar: máscaras y etiqueta con confianza, FPS en pantalla (≥ 10), pie "REGISTRO ON | GPS simulado", y el aviso "REGISTRADO #n". Si sale `reductor`, mencionar que queda marcado para revisión.
3. (1:00–1:10) Cerrar con `q`. Mostrar el resumen impreso (FPS, registros).
4. (1:10–1:50) Generar y abrir el mapa:
   ```
   python dashboard/mapa.py --csv registros/demo.csv
   ```
   Abrir `registros/mapa.html`: puntos por clase, panel de resumen, ventana emergente de un punto (captura, hora, confianza). Mostrar `registros/demo.csv` en un editor.
5. Decir una frase de limitaciones (modelo entrenado con Bagdad; revisión humana).

## Ubicación real (opcional)
Grabar con el celular una ruta en un app que exporte GPX y usar `--gps archivo:ruta.gpx`. Si no, dejar `--gps sim` y decir en el video que la ruta es simulada.

## Entrega
Los `.mp4` están ignorados por git. Súbelo a Drive (`VialVision/`) y pon el enlace en el README (sección "Video de respaldo"). Si pesa < 50 MB también puedes `git add -f docs/video_respaldo.mp4`.
