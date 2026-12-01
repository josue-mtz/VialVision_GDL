#!/usr/bin/env python
"""
Fija las versiones de requirements.txt / requirements-app.txt con las que REALMENTE estás usando (reproducibilidad, A5).

    python scripts/congelar_versiones.py requirements.txt        # en Colab (donde entrenaste)
    python scripts/congelar_versiones.py requirements-app.txt    # en tu laptop (donde corre la demo)

Reescribe el archivo cambiando `paquete>=x` por `paquete==versión_instalada`. Los paquetes que no estén instalados se dejan
como estaban y se listan al final. Para volver atrás: git checkout -- <archivo>.
"""
import re
import sys
from importlib import metadata
from pathlib import Path


def main():
    """Reemplaza restricciones de versión por las versiones instaladas en este Python."""
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    out, faltan = [], []
    for linea in p.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(?:[<>=!~]=?.*)?$", linea)
        if not m or linea.strip().startswith("#"):
            out.append(linea)
            continue
        nombre = m.group(1)
        try:
            v = metadata.version(nombre)
            out.append(f"{nombre}=={v}")
        except metadata.PackageNotFoundError:
            faltan.append(nombre)
            out.append(linea)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{p} actualizado con las versiones instaladas.")
    if faltan:
        print("No instalados (se dejaron igual):", ", ".join(faltan))
    print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
