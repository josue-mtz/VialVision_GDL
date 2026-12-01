#!/usr/bin/env python
"""Barrido de umbrales SIN modelo ni GPU (solo pandas). Usa el CSV que dejó ood_eval.py.
python src/ood_sweep.py --name unet --labels docs/ood_etiquetas.csv
Sirve para elegir el umbral de confianza / área mínima de la Fase 5 con evidencia propia."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ood_logic import sweep, summarize, valid_classes  # noqa: E402


def main():
    """Recalcula métricas para varios umbrales a partir de un CSV existente."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--labels", default=str(ROOT / "docs" / "ood_etiquetas.csv"))
    ap.add_argument("--eval-dir", default=str(ROOT / "eval"))
    ap.add_argument("--conf", type=float, default=0.70)
    ap.add_argument("--min-area", type=float, default=0.5)
    a = ap.parse_args()
    o = pd.read_csv(Path(a.eval_dir) / f"ood_{a.name}.csv")
    lab = pd.read_csv(a.labels)
    d = o[["imagen"]].copy()
    d["validas"] = [valid_classes(r, a.conf, a.min_area) for r in o.to_dict("records")]
    s = summarize(d, lab)
    s.update({"n_imagenes": len(o), "umbral_conf": a.conf, "area_min_pct": a.min_area})
    (Path(a.eval_dir) / f"ood_{a.name}_resumen.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str))
    if s["etiquetas_desconocidas"]:
        print("⚠️ etiquetas no reconocidas:", s["etiquetas_desconocidas"])
    print(f"=== Resumen (conf ≥ {a.conf}, área ≥ {a.min_area}%) sobre {len(o)} fotos ===")
    print(f"Falsos positivos en fotos sin daño:   {s['falsos_positivos_sin_dano']}/{s['imagenes_sin_dano']}")
    print(f"Falsos positivos en alcantarillas:    {s['falsos_positivos_distractor']}/{s['imagenes_distractor']}")
    print(f"Fotos con daño detectado (alguna clase esperada): {s['aciertos']}/{s['imagenes_con_dano']}")
    for c, v in s["recall_por_clase"].items():
        if v["n"]:
            print(f"   {c:20s} {v['aciertos']}/{v['n']}")
    print("\n=== Barrido de umbrales ===")
    t = sweep(o, lab).round(3)
    t.to_csv(Path(a.eval_dir) / f"ood_{a.name}_barrido_umbrales.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
