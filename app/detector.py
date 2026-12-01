"""
Motor de inferencia de VialVision GDL (Fase 4). Solo usa numpy + OpenCV + onnxruntime (sin torch),
para que la demo corra en cualquier laptop con `pip install -r requirements-app.txt`.

Preprocesado IDÉNTICO al de entrenamiento (src/transforms.py, get_val_transform):
  Resize directo (sin conservar proporción) a HxW del modelo, INTER_LINEAR  ->  /255  ->  media/desv. ImageNet.

Criterio de "detección válida" (el mismo de eval/ood_*.csv y el que usará la Fase 5):
  una clase cuenta si ocupa >= min_area % de la imagen Y su confianza media >= conf.
  Confianza media = probabilidad softmax media de los píxeles que el modelo asignó a esa clase.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["background", "grieta_longitudinal", "grieta_transversal",
           "piel_cocodrilo", "bache", "reductor"]          # mismos ids que src/eda.py
COLORS_RGB = np.array([[0, 0, 0], [255, 0, 0], [255, 165, 0], [255, 255, 0],
                       [0, 120, 255], [180, 0, 255]], dtype=np.uint8)
COLORS_BGR = COLORS_RGB[:, ::-1].copy()
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0


@dataclass
class Detection:
    """Resultado resumido de una clase detectada en una imagen."""

    cls_id: int
    name: str
    area_pct: float          # % del área de la imagen
    conf: float              # confianza media (0-1)
    valid: bool              # cumple conf >= umbral y area >= area mínima


@dataclass
class Result:
    """Máscara predicha, detecciones por clase y tiempos de cada etapa."""

    pred: np.ndarray                      # HxW (a la resolución del modelo), uint8 con ids de clase
    detections: list = field(default_factory=list)   # una Detection por clase presente (sin background)
    t_pre_ms: float = 0.0
    t_infer_ms: float = 0.0
    t_post_ms: float = 0.0

    @property
    def valid(self):
        """Lista solo las detecciones que superan los umbrales configurados."""
        return [d for d in self.detections if d.valid]


def to_bgr3(frame) -> np.ndarray:
    """Acepta gris, BGRA o BGR y devuelve BGR uint8 de 3 canales. Lanza ValueError si el cuadro no sirve."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("cuadro vacío o inválido")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] != 3:
        raise ValueError(f"número de canales no soportado: {frame.shape[2]}")
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        raise ValueError("cuadro demasiado pequeño")
    return frame


class Detector:
    """Carga el modelo ONNX y realiza preprocesamiento, inferencia y posprocesamiento."""

    def __init__(self, model_path: str, conf: float = 0.70, min_area: float = 0.5,
                 threads: int = 0, size: int = 512, spin: bool = True):
        """Configura ONNX Runtime y reserva buffers reutilizables para la entrada."""
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"No encuentro el modelo: {model_path}")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            so.intra_op_num_threads = threads
        if not spin:                                   # evita que los hilos de ORT se queden esperando activos (mejor si hay otros hilos)
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h = h if isinstance(h, int) else size        # eje dinámico -> --size
        self.w = w if isinstance(w, int) else size
        self.model_path = model_path
        self.conf = conf
        self.min_area = min_area
        self.threads = threads
        self.spin = spin
        # reutiliza buffers para no reservar memoria en cada cuadro
        self._buf = np.empty((1, 3, self.h, self.w), dtype=np.float32)
        self._rgb = np.empty((self.h, self.w, 3), dtype=np.float32)

    # ------------------------------------------------------------------ preproceso
    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """Redimensiona, convierte BGR a RGB, normaliza y organiza la imagen como tensor."""
        small = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        np.subtract(rgb, MEAN, out=self._rgb, dtype=np.float32)
        np.divide(self._rgb, STD, out=self._rgb)
        self._buf[0] = self._rgb.transpose(2, 0, 1)
        return self._buf

    # ------------------------------------------------------------------ inferencia
    def infer(self, frame) -> Result:
        """Infiere las clases por píxel y calcula confianza, área y tiempos por clase."""
        import time
        bgr = to_bgr3(frame)
        t0 = time.perf_counter()
        x = self.preprocess(bgr)
        t1 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: x})[0][0]      # (C, H, W)
        t2 = time.perf_counter()
        pred = logits.argmax(0).astype(np.uint8)
        counts = np.bincount(pred.ravel(), minlength=len(CLASSES))
        total = pred.size
        dets = []
        for c in range(1, len(CLASSES)):
            n = int(counts[c])
            if n == 0:
                continue
            # confianza = softmax máx. solo en los píxeles de esa clase (barato: son pocos)
            l = logits[:, pred == c]                                    # (C, n)
            p = np.exp(l - l.max(0, keepdims=True))
            conf = float((p[c] / p.sum(0)).mean())
            area = 100.0 * n / total
            dets.append(Detection(c, CLASSES[c], area, conf,
                                  valid=(conf >= self.conf and area >= self.min_area)))
        t3 = time.perf_counter()
        return Result(pred, dets, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)


# ---------------------------------------------------------------------- dibujo
def draw(frame_bgr: np.ndarray, res: Result | None, alpha: float = 0.45, show_all: bool = False,
         show_masks: bool = True) -> np.ndarray:
    """Superpone máscaras (solo clases válidas, o todas con show_all), contornos y etiqueta 'clase conf% área%'."""
    out = frame_bgr.copy()
    if res is None:
        return out
    H, W = out.shape[:2]
    keep = [d for d in res.detections if d.valid or show_all]
    if not keep:
        return out
    ids = np.zeros(res.pred.shape, dtype=np.uint8)
    for d in keep:
        ids[res.pred == d.cls_id] = d.cls_id
    ids = cv2.resize(ids, (W, H), interpolation=cv2.INTER_NEAREST)
    if show_masks:
        m = ids > 0
        col = COLORS_BGR[ids]
        out[m] = (out[m] * (1 - alpha) + col[m] * alpha).astype(np.uint8)
    for d in keep:
        mask = (ids == d.cls_id).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = tuple(int(v) for v in COLORS_BGR[d.cls_id])
        cv2.drawContours(out, cnts, -1, color, 2)
        if cnts:
            big = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(big)
            label = f"{d.name} {d.conf * 100:.0f}%" + ("" if d.valid else " (baja)")
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y0 = max(y - 4, th + 6)
            cv2.rectangle(out, (x, y0 - th - 6), (x + tw + 6, y0 + bl - 2), color, -1)
            txt_col = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
            cv2.putText(out, label, (x + 3, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_col, 1, cv2.LINE_AA)
    return out
