"""
Prepara IRD-Dataset -> data/processed/{images,masks}/{train,val,test}  + splits.csv

Qué resuelve respecto a la versión anterior:
  1. Usa el manifiesto oficial (data/ird_manifest.csv) como fuente de verdad:
     ya trae source, has_mask, lat, lon. Ya no dependes de adivinar nombres.
  2. Tolera imágenes renombradas con prefijo (dashcam_, drone_, mobile_).
  3. Convierte TODAS las máscaras a PNG indexado (0..5) usando labelmap.txt,
     sea que vengan en modo P (paleta) o RGB. Así dataset.py ya no puede
     leer valores de color por error.
  4. Split SIN fuga: se agrupan las imágenes por celda geográfica (~200 m) y
     se asignan grupos completos a train/val/test. Dos fotos de la misma
     calle/tramo nunca quedan en splits distintos.
  5. Imágenes de fondo (sin máscara) -> máscara en ceros del tamaño real.

IDs de clase del proyecto (los de src/dataset.py):
  0 background | 1 grieta_longitudinal | 2 grieta_transversal
  3 piel_cocodrilo | 4 bache | 5 reductor

Uso (en Colab):
  python src/prepare_data.py \
      --images-root /content/drive/MyDrive/ird_dataset \
      --masks /content/drive/MyDrive/ird_dataset/masks/SegmentationClass \
      --dst /content/processed
"""
import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PREFIXES = ("dashcam_", "drone_", "mobile_")
CELL_DEG = 0.002  # ~200 m en Bagdad


# ---------------------------------------------------------------- labelmap
def name_to_project_id(name: str) -> int:
    """Convierte nombres habituales del labelmap al ID de clase del proyecto."""
    n = name.lower()
    if "background" in n or n in {"_background_", "bg"}:
        return 0
    if "longitudinal" in n or n.startswith("d00"):
        return 1
    if "transverse" in n or n.startswith("d10"):
        return 2
    if "alligator" in n or "cocodrilo" in n or n.startswith("d20"):
        return 3
    if "pothole" in n or "bache" in n or n.startswith("d40"):
        return 4
    if "speed" in n or "bump" in n or "reductor" in n or "tope" in n:
        return 5
    raise ValueError(f"Clase desconocida en labelmap: {name!r}")


def parse_labelmap(path: Path):
    """labelmap.txt (formato CVAT/VOC): `nombre:R,G,B::`  -> lista en orden."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, rgb = line.split(":")[:2]
        r, g, b = (int(x) for x in rgb.split(","))
        entries.append((name.strip(), (r, g, b)))
    return entries


class MaskConverter:
    """Convierte una máscara VOC a ids del proyecto (uint8, 0..5)."""

    def __init__(self, labelmap_path):
        """Lee el mapa de clases y prepara tablas de conversión para máscaras paleta/RGB."""
        self.entries = parse_labelmap(labelmap_path) if labelmap_path else None
        self.unknown = Counter()
        if self.entries:
            print("labelmap ->", [(i, n, name_to_project_id(n))
                                  for i, (n, _) in enumerate(self.entries)])
            self.idx_lut = np.zeros(256, dtype=np.uint8)  # índice de paleta -> id
            for i, (n, _) in enumerate(self.entries):
                self.idx_lut[i] = name_to_project_id(n)
            self.rgb_map = {rgb: name_to_project_id(n) for n, rgb in self.entries}
        else:
            print("[AVISO] sin labelmap: asumo que la máscara YA trae ids 0..5")

    def __call__(self, path: Path) -> np.ndarray:
        """Abre una máscara desde disco y devuelve sus IDs de clase."""
        return self.convert_image(Image.open(path))

    def convert_image(self, im: Image.Image) -> np.ndarray:
        """Convierte una máscara PIL de paleta, color o escala de grises a IDs 0–5."""
        if im.mode == "P":                       # paleta: usar ÍNDICES, no colores
            arr = np.array(im)
            if self.entries:
                bad = arr[arr >= len(self.entries)]
                for v in np.unique(bad):
                    self.unknown[int(v)] += int((bad == v).sum())
                return self.idx_lut[arr]
            return arr.astype(np.uint8)
        if im.mode in ("RGB", "RGBA"):
            if not self.entries:
                raise SystemExit("Máscaras RGB: necesito --labelmap para decodificar.")
            rgb = np.array(im.convert("RGB"))
            out = np.zeros(rgb.shape[:2], dtype=np.uint8)
            seen = np.zeros(rgb.shape[:2], dtype=bool)
            for color, pid in self.rgb_map.items():
                m = (rgb == color).all(-1)
                out[m] = pid
                seen |= m
            if (~seen).any():
                self.unknown[-1] += int((~seen).sum())
            return out
        return np.array(im.convert("L"), dtype=np.uint8)  # L: ya son ids


# ---------------------------------------------------------------- matching
def norm_key(stem: str, valid_keys) -> str:
    """Normaliza el nombre base y quita prefijos de fuente si la clave coincide."""
    k = stem.lower()
    if k in valid_keys:
        return k
    for p in PREFIXES:
        if k.startswith(p) and k[len(p):] in valid_keys:
            return k[len(p):]
    return k


def index_files(root: Path, valid_keys, recursive=True):
    """Indexa archivos de imagen por nombre normalizado para emparejarlos con el manifiesto."""
    it = root.rglob("*") if recursive else root.iterdir()
    idx = {}
    for p in it:
        if p.is_file() and p.suffix.lower() in VALID_EXT:
            idx.setdefault(norm_key(p.stem, valid_keys), p)
    return idx


# ---------------------------------------------------------------- split
def assign_groups(df, val_ratio, test_ratio, seed):
    """Asigna grupos geográficos completos a train/val/test conservando la fuente.

    Mezcla los grupos con una semilla fija y distribuye primero los más grandes
    para aproximarse a las proporciones solicitadas sin dividir un grupo.
    """
    rng = random.Random(seed)
    split_of = {}
    for source, sub in df.groupby("source"):
        sizes = sub.groupby("group").size().to_dict()
        groups = sorted(sizes)
        rng.shuffle(groups)
        groups.sort(key=lambda g: -sizes[g])  # grandes primero -> mejor reparto
        n = len(sub)
        target = {"train": n * (1 - val_ratio - test_ratio),
                  "val": n * val_ratio, "test": n * test_ratio}
        have = {"train": 0, "val": 0, "test": 0}
        for g in groups:
            s = max(target, key=lambda k: (target[k] - have[k]) / target[k])
            split_of[g] = s
            have[s] += sizes[g]
    return df["group"].map(split_of)


_CONV = None


def _init_worker(labelmap):
    """Inicializa el convertidor de máscaras local a cada proceso trabajador."""
    global _CONV
    _CONV = MaskConverter(labelmap) if labelmap else MaskConverter(None)


def _process_one(job):
    """Reduce y guarda una imagen y su máscara con dimensiones coincidentes.

    Omite pares ya procesados, reintenta lecturas fallidas y devuelve un
    contador de valores de máscara no reconocidos.
    """
    img_path, msk_path, split, stem, dst, max_side = job
    dst = Path(dst)
    out_img = dst / "images" / split / (stem + ".jpg")
    out_msk = dst / "masks" / split / (stem + ".png")
    if out_img.exists() and out_msk.exists():
        return Counter()
    import time
    for intento in range(4):                      # Drive a veces falla al leer: reintenta
        try:
            im = Image.open(img_path); im.size
            break
        except OSError:
            if intento == 3:
                raise
            time.sleep(2 * (intento + 1))
    with im:
        W, H = im.size
        sc = min(1.0, max_side / max(W, H))
        tw, th = max(1, round(W * sc)), max(1, round(H * sc))
        im.draft("RGB", (tw, th))                 # decodifica JPEG ya reducido (rápido)
        img = im.convert("RGB").resize((tw, th), Image.LANCZOS)
    if msk_path:
        with Image.open(msk_path) as mi:
            mi = mi.resize((tw, th), Image.NEAREST)   # NEAREST: no inventa colores/ids
            m = _CONV.convert_image(mi)
    else:
        m = np.zeros((th, tw), dtype=np.uint8)
    # primero la máscara, al final la imagen: así "existe imagen" => par completo
    Image.fromarray(m).save(out_msk)
    img.save(out_img, quality=95)
    return Counter(_CONV.unknown)


def main():
    """Empareja el manifiesto con archivos, crea particiones y procesa el dataset.

    ``--dry-run`` solo informa sobre los archivos encontrados; sin esa opción,
    escribe imágenes/máscaras reducidas y el CSV de particiones en ``--dst``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-root", required=True,
                    help="Carpeta donde están (en cualquier subcarpeta) las imágenes")
    ap.add_argument("--masks", required=True, help="Carpeta SegmentationClass")
    ap.add_argument("--labelmap", default=None,
                    help="labelmap.txt (default: <masks>/../labelmap.txt)")
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1]
                                              / "data" / "ird_manifest.csv"))
    ap.add_argument("--dst", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cell", type=float, default=CELL_DEG)
    ap.add_argument("--max-side", type=int, default=1024,
                    help="Lado mayor al que se reducen imágenes y máscaras (originales 4K)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=0.25,
                    help="Fracción del dataset a usar (estratificada por fuente y has_mask). 1.0 = todo")
    ap.add_argument("--dry-run", action="store_true",
                    help="Solo reporta emparejamiento y split; no copia nada")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest, encoding="utf-8-sig")
    df["key"] = df.image_name.str.rsplit(".", n=1).str[0].str.lower()
    keys = set(df.key)

    img_idx = index_files(Path(a.images_root), keys)
    msk_idx = index_files(Path(a.masks), keys, recursive=False)
    df["img_path"] = df.key.map(img_idx)
    df["msk_path"] = df.key.map(msk_idx)

    print("\n=== EMPAREJAMIENTO (manifiesto = 4352) ===")
    print(df.groupby("source").agg(
        en_manifiesto=("key", "count"),
        imagen_encontrada=("img_path", lambda s: s.notna().sum()),
        mascara_esperada=("has_mask", "sum"),
        mascara_encontrada=("msk_path", lambda s: s.notna().sum())))
    no_img = df[df.img_path.isna()]
    no_msk = df[df.has_mask & df.msk_path.isna() & df.img_path.notna()]
    print(f"Sin imagen en disco: {len(no_img)} "
          f"{dict(Counter(no_img.source))}  ej: {no_img.image_name.head(3).tolist()}")
    print(f"has_mask=True pero sin PNG: {len(no_msk)} ej: {no_msk.image_name.head(3).tolist()}")

    # Solo trabajamos con lo que existe
    df = df[df.img_path.notna()].copy()
    df = df[~(df.has_mask & df.msk_path.isna())].copy()  # descarta inconsistentes
    if df.empty:
        raise SystemExit("Nada que procesar. Revisa --images-root / --masks.")

    if a.fraction < 1.0:
        keep = df.groupby(["source", "has_mask"]).sample(frac=a.fraction, random_state=a.seed).index
        df = df.loc[keep].copy()
        print(f"\n[SUBMUESTREO] usando {len(df)} imágenes ({a.fraction:.0%}), seed={a.seed}")

    df["group"] = (df.source + "_"
                   + (df.lat / a.cell).round().astype(int).astype(str) + "_"
                   + (df.lon / a.cell).round().astype(int).astype(str))
    df["split"] = assign_groups(df, a.val, a.test, a.seed)

    # ---- verificación de fuga (a nivel de grupo geográfico)
    spl_per_group = df.groupby("group").split.nunique()
    assert (spl_per_group == 1).all(), "FUGA: un grupo geográfico cae en 2 splits"
    print("\n=== SPLIT (por celda geográfica ~200 m, seed=%d) ===" % a.seed)
    print(pd.crosstab(df.source, df.split, margins=True))
    print(f"Grupos geográficos: {df.group.nunique()}  | grupos en >1 split: 0 ✅")

    if a.dry_run:
        return

    labelmap = a.labelmap or str(Path(a.masks).parent / "labelmap.txt")
    conv = MaskConverter(labelmap if Path(labelmap).exists() else None)

    dst = Path(a.dst)
    for s_ in ("train", "val", "test"):
        (dst / "images" / s_).mkdir(parents=True, exist_ok=True)
        (dst / "masks" / s_).mkdir(parents=True, exist_ok=True)

    jobs = [(str(r.img_path), str(r.msk_path) if r.has_mask else None, r.split,
             Path(r.image_name).stem, str(dst), a.max_side) for r in df.itertuples()]
    unknown = Counter()
    from multiprocessing import Pool
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda it, **k: it
    with Pool(a.workers, initializer=_init_worker,
              initargs=(labelmap if Path(labelmap).exists() else None,)) as pool:
        for unk in tqdm(pool.imap_unordered(_process_one, jobs, chunksize=8),
                        total=len(jobs), desc="procesando"):
            unknown.update(unk)

    out = df[["image_name", "source", "has_mask", "lat", "lon", "group", "split"]]
    out.to_csv(dst / "splits.csv", index=False)
    if unknown:
        print(f"[AVISO] valores/colores no reconocidos en máscaras (→ fondo): {dict(unknown)}")
    print(f"\n✅ Listo en {dst}  (splits.csv incluido)")


if __name__ == "__main__":
    main()
