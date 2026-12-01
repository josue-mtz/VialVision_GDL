#!/usr/bin/env python
"""
Fase 3 — Tabla comparativa de arquitecturas (calidad + tamaño + latencia).

  python src/compare_models.py --names unet deeplabv3plus --tag colab

Lee  eval/<name>_metrics.json  (train.py)  y  eval/benchmark_<name>_<tag>.json  (export_benchmark.py).
Escribe docs/comparacion_modelos.md, eval/comparacion_modelos.csv y eval/comparacion_modelos.png.
La recomendación automática elige por mIoU de daños en VALIDACIÓN (nunca por test) entre los modelos que
cumplen la latencia objetivo en CPU con ONNX. Es una sugerencia: la decisión final la tomas tú y la justificas.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAMAGE = ["grieta_longitudinal", "grieta_transversal", "piel_cocodrilo", "bache", "reductor"]


def md_table(df: pd.DataFrame) -> str:
    """Convierte un DataFrame en una tabla Markdown sencilla."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("—" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def f(x, d=3):
    """Redondea un valor numérico y conserva NaN cuando el dato no existe."""
    return np.nan if x is None else round(float(x), d)


def load_rows(names, eval_dir: Path, tag: str):
    """Combina métricas de entrenamiento y benchmarks en una fila por modelo."""
    rows = []
    for n in names:
        m = json.loads((eval_dir / f"{n}_metrics.json").read_text())
        bp = eval_dir / f"benchmark_{n}_{tag}.json"
        b = json.loads(bp.read_text()) if bp.exists() else {}
        lat = b.get("latency", {})
        g = lambda k, f_="mean_ms": f(lat.get(k, {}).get(f_), 1) if lat.get(k) else np.nan  # noqa: E731
        r = {"modelo": n, "arch": m["arch"], "encoder": m["encoder"],
             "params_M": f(m["params_millions"], 2), "MB_fp32": f(m["size_mb_fp32"], 1),
             "MB_onnx": f(b.get("onnx_size_mb"), 1) if b else np.nan,
             "mIoU_dano_val": f(m["val"]["miou_damage"]), "mIoU_dano_test": f(m["test"]["miou_damage"]),
             "mIoU_todo_test": f(m["test"]["miou_all"]),
             "ms_pytorch_cpu": g("pytorch_cpu_fp32"), "ms_onnx_cpu": g("onnxruntime_cpu_fp32"),
             "fps_onnx_cpu": g("onnxruntime_cpu_fp32", "fps"),
             "ms_gpu_fp32": g("pytorch_gpu_fp32"), "ms_gpu_fp16": g("pytorch_gpu_fp16"),
             "mejor_epoca": m["best_epoch"]}
        for c in DAMAGE:
            r[f"IoU_test_{c}"] = f(m["test"]["iou_per_class"][c], 2)
            r[f"IoU_val_{c}"] = f(m["val"]["iou_per_class"][c], 2)
        r["_hw"] = b.get("hardware", {})
        rows.append(r)
    return pd.DataFrame(rows)


def recommend(df: pd.DataFrame, max_ms: float):
    """Sugiere el modelo con mejor mIoU de validación entre los que cumplen latencia."""
    ok = df[df.ms_onnx_cpu.notna() & (df.ms_onnx_cpu <= max_ms)]
    if ok.empty:
        return None, f"Ningún modelo cumple ≤ {max_ms:.0f} ms en CPU con ONNX en esta máquina (medición de Colab)."
    top = ok.mIoU_dano_val.max()
    cand = ok[ok.mIoU_dano_val >= top - 0.01].sort_values("ms_onnx_cpu")   # empate técnico (≤0.01) -> el más rápido
    w = cand.iloc[0]
    why = (f"Entre los modelos con ≤ {max_ms:.0f} ms en CPU (ONNX), `{w.modelo}` tiene el mejor mIoU de daños en "
           f"validación ({w.mIoU_dano_val}); ")
    why += ("se considera empate técnico (diferencia ≤ 0.01) y se prefiere el más rápido." if len(cand) > 1
            else "no hay otro dentro de 0.01.")
    return w.modelo, why


def main():
    """Genera tablas de calidad/eficiencia, recomendación y gráfica de comparación."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--tag", default="colab")
    ap.add_argument("--eval-dir", default=str(ROOT / "eval"))
    ap.add_argument("--docs-dir", default=str(ROOT / "docs"))
    ap.add_argument("--max-ms", type=float, default=100.0, help="latencia objetivo en CPU (10 FPS = 100 ms)")
    a = ap.parse_args()
    eval_dir, docs_dir = Path(a.eval_dir), Path(a.docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    df = load_rows(a.names, eval_dir, a.tag)
    hw = next((h for h in df["_hw"] if h), {})
    df.drop(columns="_hw").to_csv(eval_dir / "comparacion_modelos.csv", index=False)

    calidad = df[["modelo", "encoder", "mIoU_dano_val", "mIoU_dano_test", "mIoU_todo_test"]
                 + [f"IoU_test_{c}" for c in DAMAGE]]
    efic = df[["modelo", "params_M", "MB_fp32", "MB_onnx", "ms_pytorch_cpu", "ms_onnx_cpu", "fps_onnx_cpu",
               "ms_gpu_fp32", "ms_gpu_fp16"]]
    win, why = recommend(df, a.max_ms)

    md = f"""# Comparación de arquitecturas

**Protocolo (idéntico para todos):** mismas particiones (`data/splits.csv`, sin fuga geográfica), semilla 42,
entrada 512×512, misma loss (CE ponderada con pesos recortados a 10 + Dice), AdamW lr 3e-4, hasta 30 épocas con
early stopping (paciencia 10) y selección del mejor checkpoint **por mIoU de daños en validación**. Test se evalúa una vez.

## Calidad
mIoU de daños = promedio de IoU de las 5 clases de daño (sin `background`).

{md_table(calidad)}

## Tamaño y latencia (batch 1, 512×512)
Hardware de medición: {json.dumps({k: v for k, v in hw.items() if k in ('cpu','cpu_count','torch_threads','gpu')}, ensure_ascii=False)}.
La latencia de CPU **cambia con la máquina**: se re-mide el `.onnx` en la laptop de la demo (Fase 4).

{md_table(efic)}

## Recomendación automática (a validar por el equipo)
{why}

{'**Modelo sugerido: `' + win + '`**' if win else '_Sin sugerencia automática._'}
"""
    (docs_dir / "comparacion_modelos.md").write_text(md, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 5))
    d = df[df.ms_onnx_cpu.notna()]
    if len(d):
        ax.scatter(d.ms_onnx_cpu, d.mIoU_dano_val, s=60 + 40 * d.params_M, alpha=0.6)
        for _, r in d.iterrows():
            ax.annotate(r.modelo, (r.ms_onnx_cpu, r.mIoU_dano_val), xytext=(6, 6), textcoords="offset points")
        ax.axvline(a.max_ms, ls="--", c="gray"); ax.text(a.max_ms, ax.get_ylim()[0], " 10 FPS", color="gray")
    ax.set_xlabel("latencia ONNX en CPU (ms, menor = mejor)"); ax.set_ylabel("mIoU de daños en val")
    ax.set_title("Calidad vs velocidad (tamaño de burbuja = parámetros)")
    plt.tight_layout(); plt.savefig(eval_dir / "comparacion_modelos.png", dpi=120); plt.close()

    print(md)


if __name__ == "__main__":
    main()
