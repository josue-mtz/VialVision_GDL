"""Lógica pura (solo pandas/numpy) de la prueba fuera de distribución: etiquetas, métricas y barrido de umbrales.
La usan src/ood_eval.py (con el modelo) y src/ood_sweep.py (sin modelo, sobre el CSV ya generado)."""
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

DAMAGE = ["grieta_longitudinal", "grieta_transversal", "piel_cocodrilo", "bache", "reductor"]
CRACKS = ["grieta_longitudinal", "grieta_transversal"]

NONE_WORDS = {"ninguno", "ninguna", "sin_dano", "nada", "no"}
# objetos que NO son daño pero se parecen (distractores): cualquier alarma sobre ellos es falso positivo
DISTRACTOR_WORDS = {"alcantarilla", "alcantarillas", "coladera", "coladeras", "rejilla", "rejillas", "registro"}
ALIASES = {
    "grieta": CRACKS, "grietas": CRACKS,
    "bache": ["bache"], "baches": ["bache"],
    "reductor": ["reductor"], "reductores": ["reductor"], "tope": ["reductor"], "topes": ["reductor"],
    "piel_cocodrilo": ["piel_cocodrilo"], "piel": ["piel_cocodrilo"], "cocodrilo": ["piel_cocodrilo"],
}


def _norm(t):
    """Normaliza una etiqueta quitando acentos, espacios y diferencias de mayúsculas."""
    t = unicodedata.normalize("NFD", str(t).lower().strip())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").replace(" ", "_")


def parse_expected(txt):
    """Devuelve (clases_esperadas:set, tipo, desconocidas:list).
    tipo: 'dano' | 'ninguno' | 'distractor' | None (fila vacía, se ignora)."""
    if txt is None or (isinstance(txt, float) and np.isnan(txt)) or str(txt).strip() == "":
        return set(), None, []
    cls, unknown, distractor = set(), [], False
    for tok in str(txt).replace(",", "+").split("+"):
        t = _norm(tok)
        if not t or t in NONE_WORDS:
            continue
        if t in DISTRACTOR_WORDS:
            distractor = True
        elif t in ALIASES:
            cls.update(ALIASES[t])
        else:
            unknown.append(tok.strip())
    if cls:
        return cls, "dano", unknown
    return set(), ("distractor" if distractor else "ninguno"), unknown


def summarize(df, labels):
    """Compara alarmas por imagen con las etiquetas humanas y calcula resultados OOD.

    Separa imágenes sin daño, imágenes con distractores (como rejillas) e
    imágenes con daño; también registra clases acertadas, extras y etiquetas
    que no reconoce.
    """
    lab = {Path(str(i)).stem.lower(): parse_expected(e) for i, e in zip(labels.imagen, labels.esperado)}
    unk = sorted({u for (_, _, us) in lab.values() for u in us})
    n = {"ninguno": 0, "distractor": 0, "dano": 0}
    fp = {"ninguno": 0, "distractor": 0}
    hit = extras = 0
    por_clase = {c: {"n": 0, "aciertos": 0} for c in DAMAGE}
    detail = []
    for r in df.itertuples():
        exp, kind, _ = lab.get(Path(r.imagen).stem.lower(), (set(), None, []))
        if kind is None:
            continue
        val = set(r.validas)
        n[kind] += 1
        if kind in fp:
            bad = bool(val)
            fp[kind] += bad
            detail.append((r.imagen, kind, sorted(val), "FALSO POSITIVO" if bad else "ok"))
        else:
            ok = bool(exp & val)
            hit += ok
            extras += len(val - exp)
            for c in exp:
                por_clase[c]["n"] += 1
                por_clase[c]["aciertos"] += c in val
            detail.append((r.imagen, "+".join(sorted(exp)), sorted(val), "acierto" if ok else "NO DETECTADO"))
    rate = lambda a, b: (a / b) if b else None  # noqa: E731
    return {"imagenes_sin_dano": n["ninguno"], "falsos_positivos_sin_dano": fp["ninguno"],
            "tasa_fp_sin_dano": rate(fp["ninguno"], n["ninguno"]),
            "imagenes_distractor": n["distractor"], "falsos_positivos_distractor": fp["distractor"],
            "tasa_fp_distractor": rate(fp["distractor"], n["distractor"]),
            "imagenes_con_dano": n["dano"], "aciertos": hit, "tasa_acierto": rate(hit, n["dano"]),
            "clases_extra_detectadas": extras, "recall_por_clase": por_clase,
            "etiquetas_desconocidas": unk, "detalle": detail}


def valid_classes(row, conf, min_area):
    """Devuelve clases cuya confianza y área superan ambos umbrales."""
    out = []
    for c in DAMAGE:
        a, cf = row.get(f"area_{c}"), row.get(f"conf_{c}")
        if pd.notna(a) and pd.notna(cf) and a >= min_area and cf >= conf:
            out.append(c)
    return out


def sweep(ood_csv_df, labels, confs=(0.5, 0.6, 0.7, 0.8, 0.9), areas=(0.1, 0.5, 1.0, 2.0)):
    """Compara combinaciones de umbral usando predicciones ya guardadas en un CSV.

    Devuelve un DataFrame con tasa de acierto y tasas de falsos positivos por
    umbral de confianza y área, sin volver a ejecutar el modelo.
    """
    rows = []
    for conf in confs:
        for ar in areas:
            d = ood_csv_df[["imagen"]].copy()
            d["validas"] = [valid_classes(r, conf, ar) for r in ood_csv_df.to_dict("records")]
            s = summarize(d, labels)
            rows.append({"conf_min": conf, "area_min_%": ar,
                         "acierto_con_dano": s["tasa_acierto"],
                         "fp_sin_dano": s["tasa_fp_sin_dano"], "fp_alcantarillas": s["tasa_fp_distractor"]})
    return pd.DataFrame(rows)
