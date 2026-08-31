"""Full microplate pipeline: Stage 1 align → Stage 2 detect → Stage 3 classify.

Ported from full_pipeline.ipynb. Changed: accepts a grayscale array directly
(run_array) so the napari widget needs no temporary files. Models lazy-load once.
"""

import os
import sys
from pathlib import Path

import time

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn

from ._models import EfficientNetCorner, order_corners_tl_tr_br_bl
from ._weights import resolve_weight

# ── The ch=1 ultralytics fork is VENDORED in the package (napari_microplate/_vendor).
# _vendor goes to the front of sys.path so `import ultralytics` (and its internal
# absolute imports) resolve to this vendored copy, not the pip package. ──
_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

# ─────────────────────────────────────────────
# CONFIG — must match the notebook 1:1 (don't tweak individual values)
# ─────────────────────────────────────────────
STAGE1_VARIANT  = 'b3'
STAGE1_IMG_SIZE = 896

STAGE2_CONF = 0.05
STAGE2_IOU  = 0.15
STAGE2_MAX  = 384

STAGE3_SIZE = 64

# Must match generate_stage2_data.py (PLATE_MARGIN = 0.08).
PLATE_MARGIN = 0.08

CLASS_NAMES = {0: 'Growth', 1: 'NoGrowth', 2: 'NoAgar'}
CLASS_COLORS = {  # BGR
    'Growth':   (0, 180, 0),
    'NoGrowth': (0, 0, 220),
    'NoAgar':   (200, 0, 200),
}


def _get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MicroplatePipeline:
    """Singleton-ish wrapper: loads the 3 models on first use, caches them afterwards."""

    def __init__(self, device=None):
        self.device = device or _get_device()
        self._model1 = None      # EfficientNetCorner
        self._model2 = None      # YOLO
        self._rf_model = None    # RandomForest
        self._w1 = None
        self._w2 = None
        self._w3 = None

    def _ensure_loaded(self, log=print):
        if self._model1 is not None:
            return
        log('[Init] Loading models (first time)...')
        self._w1 = resolve_weight('stage1')
        self._w2 = resolve_weight('stage2')
        self._w3 = resolve_weight('stage3')
        log(f'[Init] stage1 = {self._w1}\n'
            f'[Init] stage2 = {self._w2}\n'
            f'[Init] stage3 = {self._w3}')

        # Stage 1
        self._model1 = EfficientNetCorner(variant=STAGE1_VARIANT, dropout=0.0).to(self.device)
        ckpt = torch.load(str(self._w1), map_location=self.device, weights_only=False)
        state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
        self._model1.load_state_dict(state)
        self._model1.eval()

        # Stage 2 — imported after the fork has been added to sys.path
        from ultralytics import YOLO
        self._model2 = YOLO(str(self._w2))

        # Stage 3
        bundle = joblib.load(str(self._w3))
        self._rf_model = bundle['model'] if isinstance(bundle, dict) and 'model' in bundle else bundle

        dev = 'cuda' if self.device.type == 'cuda' else 'cpu'
        log(f'[Init] ready on {dev}')

    # ── Stage 1 ──────────────────────────────
    @torch.no_grad()
    def _stage1_align_array(self, img_gray, img_color=None):
        """img_gray: 2D uint8; img_color: BGR uint8 of the same size (optional).

        Returns (plate_gray, plate_color, ordered_corners_px). plate_color is
        the original-color image warped with the exact same matrix M as
        plate_gray (None when not provided).
        """
        h_o, w_o = img_gray.shape[:2]
        img_r = cv2.resize(img_gray, (STAGE1_IMG_SIZE, STAGE1_IMG_SIZE)).astype(np.float32) / 255.0
        img_r = (img_r - 0.485) / 0.229
        t = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).to(self.device)
        pred = self._model1(t).cpu().numpy().reshape(4, 2)
        corners_px = pred * np.array([w_o, h_o])
        ordered = np.array(order_corners_tl_tr_br_bl(corners_px.tolist()), dtype=np.float32)

        w_top    = np.linalg.norm(ordered[1] - ordered[0])
        w_bottom = np.linalg.norm(ordered[2] - ordered[3])
        h_left   = np.linalg.norm(ordered[3] - ordered[0])
        h_right  = np.linalg.norm(ordered[2] - ordered[1])
        plate_w = int(round((w_top + w_bottom) / 2))
        plate_h = int(round((h_left + h_right) / 2))

        out_w = int(round(plate_w * (1 + 2 * PLATE_MARGIN)))
        out_h = int(round(plate_h * (1 + 2 * PLATE_MARGIN)))
        pad_x = int(plate_w * PLATE_MARGIN)
        pad_y = int(plate_h * PLATE_MARGIN)
        dst = np.array([
            [pad_x,               pad_y],
            [pad_x + plate_w - 1, pad_y],
            [pad_x + plate_w - 1, pad_y + plate_h - 1],
            [pad_x,               pad_y + plate_h - 1],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(ordered, dst)
        plate = cv2.warpPerspective(img_gray, M, (out_w, out_h), borderValue=0)
        plate_color = (cv2.warpPerspective(img_color, M, (out_w, out_h), borderValue=0)
                       if img_color is not None else None)
        return plate, plate_color, ordered

    # ── Stage 2 ──────────────────────────────
    def _stage2_detect(self, plate_gray):
        H, W = plate_gray.shape[:2]
        res = self._model2(plate_gray, conf=STAGE2_CONF, iou=STAGE2_IOU,
                           max_det=STAGE2_MAX, verbose=False, ch=1)[0]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
                conf = float(b.conf[0])
                boxes.append((int(x1), int(y1), int(x2), int(y2), conf))
        return boxes

    # ── Stage 3 ──────────────────────────────
    def _stage3_classify(self, plate_gray, boxes, margin_ratio=0.05):
        """Returns (classes, confs): conf = RandomForest max probability."""
        if not boxes:
            return [], []
        H, W = plate_gray.shape[:2]
        crops = []
        for (x1, y1, x2, y2, _) in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = x2 - x1, y2 - y1
            half_w = bw * (1 + 2 * margin_ratio) / 2
            half_h = bh * (1 + 2 * margin_ratio) / 2
            x1c, y1c = int(cx - half_w), int(cy - half_h)
            x2c, y2c = int(cx + half_w), int(cy + half_h)
            x1c, y1c = max(0, x1c), max(0, y1c)
            x2c, y2c = min(W, x2c), min(H, y2c)
            crop = (plate_gray[y1c:y2c, x1c:x2c]
                    if x2c > x1c and y2c > y1c
                    else np.zeros((STAGE3_SIZE, STAGE3_SIZE), dtype=np.uint8))
            crop = cv2.resize(crop, (STAGE3_SIZE, STAGE3_SIZE), interpolation=cv2.INTER_AREA)
            crops.append(crop)
        X = np.stack(crops).reshape(-1, STAGE3_SIZE * STAGE3_SIZE).astype(np.float32) / 255.0
        proba = self._rf_model.predict_proba(X)
        # proba columns follow rf.classes_ (not indices 0..2) → map through classes_
        classes = self._rf_model.classes_[proba.argmax(axis=1)].tolist()
        confs = proba.max(axis=1).tolist()
        return classes, confs

    # ── Public API ───────────────────────────
    def run_array(self, img_gray, img_color=None, log=None):
        """img_gray: 2D uint8 grayscale; img_color: BGR uint8 (optional) for color warp.

        log: callable receiving a string (default print) — streams per-stage logs.
        Returns dict {orig, corners, plate, plate_color, boxes, classes, confs}.
        """
        log = log or print
        t0 = time.perf_counter()

        self._ensure_loaded(log)
        if img_gray.ndim == 3:
            img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)

        log('[Stage 1/3] Aligning plate...')
        plate, plate_color, corners = self._stage1_align_array(img_gray, img_color)
        log(f'[Stage 1/3] done in {time.perf_counter() - t0:.2f}s '
            f'→ plate {plate.shape[1]}×{plate.shape[0]} px')

        t = time.perf_counter()
        log('[Stage 2/3] Detecting wells...')
        boxes = self._stage2_detect(plate)
        log(f'[Stage 2/3] {len(boxes)} wells in {time.perf_counter() - t:.2f}s')

        t = time.perf_counter()
        log('[Stage 3/3] Classifying wells...')
        classes, confs = self._stage3_classify(plate, boxes)
        counts = {n: 0 for n in CLASS_NAMES.values()}
        for cls in classes:
            counts[CLASS_NAMES.get(int(cls), 'NoGrowth')] += 1
        log(f'[Stage 3/3] in {time.perf_counter() - t:.2f}s — '
            f'🟢 Growth={counts["Growth"]} | 🔴 NoGrowth={counts["NoGrowth"]} | '
            f'🟣 NoAgar={counts["NoAgar"]}')
        log(f'[Done] total {time.perf_counter() - t0:.2f}s')

        return {
            'orig': img_gray,
            'corners': corners,
            'plate': plate,
            'plate_color': plate_color,
            'boxes': boxes,
            'classes': classes,
            'confs': confs,
        }

    def run(self, img_path):
        """Convenience for CLI/scripts: read an image file → run_array."""
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)
        return self.run_array(img)


# Module-level singleton shared by the widget
_DEFAULT = None


def get_pipeline():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = MicroplatePipeline()
    return _DEFAULT
