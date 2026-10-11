"""Full microplate pipeline: Stage 1 align → Stage 2 detect → Stage 3 classify.

Runs the ONNX release bundle through `acam.inference` (vendored in _vendor/acam,
see scripts/sync_acam.py) — the same code path as the acam_asialab eval and the
mobile app, so results match them:
  - photos are capped to a 4800 px long side; portrait / non-3:2 frames are
    rotated / padded before Stage 1 (any camera, any orientation);
  - Stage 2 YOLO boxes are completed into the full 16×24 lattice → always 384
    wells, in A1..P24 order (missed wells are interpolated from the grid);
  - Stage 3 is the CNN on 64×64 well crops with the exported class weights; dark plates are brightness-
    normalized first (one gain per plate, from the median well brightness).
Accepts arrays directly (run_array) so the napari widget needs no temporary files.
Models lazy-load once.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ._weights import resolve_weights_dir

# ── acam (torch-free inference part) is VENDORED in the package (napari_microplate/_vendor).
# _vendor goes to the front of sys.path so `import acam` resolves to this copy. ──
_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

from acam import config as C  # noqa: E402
from acam.geometry import canonical_warp  # noqa: E402
from acam.grid import complete_grid  # noqa: E402
from acam.inference import OnnxPipeline, limit_resolution  # noqa: E402
from acam.quality import stage2_warnings  # noqa: E402

CLASS_NAMES = dict(enumerate(C.CLASS_NAMES))                       # {0: 'Growth', 1: 'NoGrowth', 2: 'NoAgar'}
CLASS_COLORS = {n: C.CLASS_COLORS_BGR[i] for i, n in CLASS_NAMES.items()}  # BGR

QC_TEXT = {
    "many_interpolated": "many wells were not seen by YOLO and were filled from the grid — check the plate corners",
    "many_snapped": "many YOLO boxes were off the grid — check the plate corners",
    "low_resolution": "wells are small in this image (low resolution) — classification may be less accurate",
}


def _print(msg):
    """Default log: print, tolerating legacy console codepages (e.g. cp1252) that cannot show →/emoji."""
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'))


class MicroplatePipeline:
    """Singleton-ish wrapper: loads the ONNX bundle on first use, caches it afterwards."""

    def __init__(self):
        self._pipe = None
        self.weights_dir = None

    def _ensure_loaded(self, log=_print):
        if self._pipe is not None:
            return
        log('[Init] Loading models (first time)...')
        self.weights_dir = resolve_weights_dir(log)
        self._pipe = OnnxPipeline(self.weights_dir)
        log(f'[Init] weights = {self.weights_dir}\n'
            f'[Init] ready (onnxruntime CPU, stage 3: {self._pipe.s3_meta.get("family")})')

    # ── Public API ───────────────────────────
    def run_array(self, img_gray, img_color=None, log=None):
        """img_gray: 2D uint8 grayscale; img_color: BGR uint8 of the same image (optional, preferred).

        log: callable receiving a string (default print) — streams per-stage logs.
        Returns dict {orig, corners, plate, plate_color, boxes, classes, confs, interpolated, warnings,
        contrast_boosted, brightness_gain}:
          corners: 4 plate corners TL,TR,BR,BL in input-image px;
          boxes: 384 (x1, y1, x2, y2, yolo_conf) on the aligned plate, A1..P24 row-major
                 (yolo_conf = 0 for wells filled from the grid);
          confs: Stage 3 probability of the predicted class.
        """
        log = log or _print
        t0 = time.perf_counter()
        self._ensure_loaded(log)
        p = self._pipe

        bgr = img_color if img_color is not None else cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        h0, w0 = bgr.shape[:2]
        work = limit_resolution(bgr)                  # long side ≤ MAX_IMAGE_SIDE (as the app)
        scale = np.array([work.shape[1] / w0, work.shape[0] / h0])

        log('[Stage 1/3] Aligning plate...')
        corners = p.stage1(work)
        warped, _, _ = canonical_warp(work, corners)
        log(f'[Stage 1/3] done in {time.perf_counter() - t0:.2f}s '
            f'→ plate {warped.shape[1]}×{warped.shape[0]} px')

        t = time.perf_counter()
        log('[Stage 2/3] Detecting wells...')
        # Dark / low-contrast plates: YOLO re-runs on a contrast-stretched copy when too many wells are missed
        raw, grid, stretched = p.stage2_grid(
            warped, lambda d: complete_grid(d, warped.shape[1], warped.shape[0], p.template))
        n_interp = int((~grid.detected).sum())
        if stretched:
            log('[Stage 2/3] dark / low-contrast image: contrast boosted for detection')
        log(f'[Stage 2/3] {len(raw)} YOLO boxes → {len(grid.boxes)} wells '
            f'({n_interp} filled from grid) in {time.perf_counter() - t:.2f}s')
        warnings = stage2_warnings(grid)
        for w in warnings:
            log(f'[Stage 2/3] ⚠ {QC_TEXT.get(w, w)}')

        t = time.perf_counter()
        log('[Stage 3/3] Classifying wells...')
        info = {}
        classes, probs = p.stage3(warped, grid.boxes, info)
        gain = float(info.get('stage3_gain', 1.0))
        if gain > 1:
            log(f'[Stage 3/3] dark image: brightness ×{gain:.2f} normalized before classification')
        counts = {n: int((classes == i).sum()) for i, n in CLASS_NAMES.items()}
        log(f'[Stage 3/3] in {time.perf_counter() - t:.2f}s — '
            f'🟢 Growth={counts["Growth"]} | 🔴 NoGrowth={counts["NoGrowth"]} | '
            f'🟣 NoAgar={counts["NoAgar"]}')
        log(f'[Done] total {time.perf_counter() - t0:.2f}s')

        b = np.round(grid.boxes).astype(int)
        return {
            'orig': img_gray,
            'corners': (corners / scale).astype(np.float32),
            'plate': cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY),
            'plate_color': warped if img_color is not None else None,
            'boxes': [(int(x1), int(y1), int(x2), int(y2), float(c))
                      for (x1, y1, x2, y2), c in zip(b, grid.conf)],
            'classes': classes.astype(int).tolist(),
            'confs': probs[np.arange(len(classes)), classes].astype(float).tolist(),
            'interpolated': (~grid.detected).tolist(),
            'warnings': warnings,
            'contrast_boosted': stretched,
            'brightness_gain': gain,
        }

    def run(self, img_path):
        """Convenience for CLI/scripts: read an image file → run_array."""
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        return self.run_array(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img_color=img)


# Module-level singleton shared by the widget
_DEFAULT = None


def get_pipeline():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = MicroplatePipeline()
    return _DEFAULT
