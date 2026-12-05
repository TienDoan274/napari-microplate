"""Chạy pipeline 3 stage bằng ONNX — bản tham chiếu Python cho app mobile.

Mỗi bước (preprocess -> model -> hậu xử lý) viết tách riêng, giống hệt những gì app làm, để:
  - eval end-to-end đúng như app (pipelines/41),
  - so khớp với kết quả app export ra (pipelines/42).
Thư mục weights chứa 3 file C.ONNX_STAGE1/2/3 (+ `stage3_meta.json` nếu có, ghi bộ đặc trưng).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from acam import config as C
from acam.geometry import canonical_warp, order_corners, round_half_up, transform_points
from acam.grid import (GridResult, GridTemplate, complete_grid, grid_from_anchors, grid_from_anchors_refined,
                       is_hybrid_counts)
from acam.models.stage3 import crops_to_array, extract_features, plate_gain, well_crop64


def _session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ─────────────────────────────────────────────
# Ảnh đầu vào
# ─────────────────────────────────────────────
def working_size(w, h, max_side=C.MAX_IMAGE_SIDE):
    """Kích thước ảnh làm việc: cạnh dài > max_side -> thu về max_side (làm tròn .5 lên); không thì giữ nguyên."""
    m = max(w, h)
    if m <= max_side:
        return w, h
    s = max_side / m
    return round_half_up(w * s), round_half_up(h * s)


def limit_resolution(img, max_side=C.MAX_IMAGE_SIDE):
    """Ảnh quá lớn -> thu nhỏ (INTER_AREA) về working_size. App làm y hệt ngay sau khi decode ảnh chụp."""
    h, w = img.shape[:2]
    nw, nh = working_size(w, h, max_side)
    return img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def load_photo(path):
    """Đọc ảnh chụp như app: cv2.imread (JPEG xoay theo EXIF, BGR) + limit_resolution."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return limit_resolution(img)


# ─────────────────────────────────────────────
# Stage 1
# ─────────────────────────────────────────────
def preprocess_stage1(img_bgr, size=C.STAGE1_IMG_SIZE, in_ch=1):
    """Khung Stage 1 (gray/BGR) -> tensor (1,in_ch,size,size): resize KHÔNG giữ tỉ lệ, (x/255 - mean)/std.
    in_ch=3 (thí nghiệm ảnh màu): BGR -> RGB, chuẩn hoá ImageNet từng kênh.
    INTER_LINEAR_EXACT (không phải INTER_LINEAR): OpenCV bản ARM (Android, HAL Carotene) cho INTER_LINEAR lệch ±1 mức
    xám ở ~15% pixel so với x86 -> góc Stage 1 lệch 1-3 px; bản EXACT cho kết quả giống hệt bit trên mọi nền tảng."""
    if in_ch == 3:
        rgb = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR_EXACT)[..., ::-1]
        x = (rgb.astype(np.float32) / 255.0 - np.float32(C.STAGE1_MEAN_RGB)) / np.float32(C.STAGE1_STD_RGB)
        return np.ascontiguousarray(x.transpose(2, 0, 1))[None].astype(np.float32)
    g = cv2.resize(to_gray(img_bgr), (size, size), interpolation=cv2.INTER_LINEAR_EXACT)
    x = (g.astype(np.float32) / 255.0 - C.STAGE1_MEAN) / C.STAGE1_STD
    return x[None, None].astype(np.float32)


def stage1_frame(w, h, aspect=C.STAGE1_CANVAS_ASPECT, tol=C.STAGE1_ASPECT_TOL):
    """Hình học khung Stage 1 — chỉ phụ thuộc kích thước ảnh (w, h). Model chỉ học khung 3:2 ngang:
    ảnh dọc -> xoay 90° cùng chiều kim đồng hồ; rồi tỉ lệ lệch > tol so với aspect -> thêm nền 2 bên (khung hẹp)
    hoặc trên / dưới (khung rộng), chia đều (phần lẻ về phải / dưới).
    -> dict rotate, pad (top, bottom, left, right), canvas (w, h), T 3x3 (px khung -> px ảnh)."""
    T = np.eye(3)
    rotate = h > w
    if rotate:   # cv2.ROTATE_90_CLOCKWISE: (x, y) -> (h-1-y, x); ngược lại x = y', y = h-1-x'
        T = np.array([[0, 1, 0], [-1, 0, h - 1], [0, 0, 1]], np.float64)
        w, h = h, w
    pad = (0, 0, 0, 0)
    a = w / h
    if abs(a / aspect - 1) > tol:
        nw, nh = (round_half_up(h * aspect), h) if a < aspect else (w, round_half_up(w / aspect))
        left, top = (nw - w) // 2, (nh - h) // 2
        pad = (top, nh - h - top, left, nw - w - left)
        T = T @ np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], np.float64)
        w, h = nw, nh
    return {"rotate": rotate, "pad": pad, "canvas": (w, h), "T": T}


def border_median(gray, frac=C.STAGE1_PAD_BORDER_FRAC):
    """Trung vị (dưới) các pixel trong viền rộng b = round(frac * cạnh ngắn) px — màu nền để pad khung Stage 1
    (như lúc train: pad bằng màu nền quanh plate)."""
    h, w = gray.shape[:2]
    b = max(1, min(round_half_up(frac * min(h, w)), min(h, w) // 2))
    v = np.concatenate([gray[:b].ravel(), gray[h - b:].ravel(), gray[b:h - b, :b].ravel(), gray[b:h - b, w - b:].ravel()])
    cum = np.cumsum(np.bincount(v, minlength=256))
    return int(np.searchsorted(cum, (len(v) + 1) // 2))


def stage1_input(img_bgr, size=C.STAGE1_IMG_SIZE, in_ch=1):
    """Ảnh làm việc -> (tensor Stage 1, T px khung -> px ảnh, (w, h) khung). in_ch=3: giữ màu, pad bằng trung vị
    viền từng kênh."""
    g = to_gray(img_bgr) if in_ch == 1 else img_bgr
    f = stage1_frame(g.shape[1], g.shape[0])
    if f["rotate"]:
        g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    if any(f["pad"]):
        val = border_median(g) if g.ndim == 2 else [border_median(np.ascontiguousarray(g[..., k])) for k in range(3)]
        g = cv2.copyMakeBorder(g, *f["pad"], cv2.BORDER_CONSTANT, value=val)
    return preprocess_stage1(g, size, in_ch), f["T"], f["canvas"]


def stage1_corners(pred, T, canvas_wh):
    """Output Stage 1 (8 số, chuẩn hoá theo khung) -> 4 góc px ảnh làm việc, TL,TR,BR,BL."""
    p = np.asarray(pred, np.float64).reshape(4, 2) * np.asarray(canvas_wh, np.float64)
    return order_corners(transform_points(p, T))


# ─────────────────────────────────────────────
# Stage 2
# ─────────────────────────────────────────────
def stretch_lut(gray, pct):
    """LUT kéo giãn tuyến tính percentile pct=(lo, hi) % của ảnh gray về 0..255 (None nếu ảnh phẳng). Percentile lấy
    theo histogram (giá trị nhỏ nhất có tần suất tích luỹ >= n*p/100), LUT số nguyên làm tròn .5 lên."""
    c = np.cumsum(np.bincount(gray.ravel(), minlength=256))
    a, b = (int(np.searchsorted(c, c[-1] * p / 100.0, side="left")) for p in pct)
    if b <= a:
        return None
    v = np.arange(256, dtype=np.int64)
    return np.clip(((v - a) * 510 + (b - a)) // (2 * (b - a)), 0, 255).astype(np.uint8)


def contrast_stretch(img, pct):
    """Gray (hoặc BGR) uint8 -> kéo giãn tương phản bằng stretch_lut tính trên gray -> Dart port giống hệt bit.
    Ảnh màu (thí nghiệm YOLO 3 kênh): cùng LUT cho cả 3 kênh."""
    lut = stretch_lut(to_gray(img), pct)
    return img if lut is None else lut[img]


def letterbox(img, size=C.STAGE2_IMG_SIZE, pad=C.STAGE2_PAD_VALUE):
    """Resize giữ tỉ lệ vào khung size x size, phần thừa = pad. -> (ảnh, scale, left, top).
    INTER_LINEAR_EXACT để app (ARM) giống hệt bit Python (xem preprocess_stage1)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round_half_up(w * r), round_half_up(h * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR_EXACT)
    left, top = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size) + img.shape[2:], pad, img.dtype)
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


def yolo_tensor(lb):
    """Ảnh letterbox 640 -> tensor YOLO /255: gray (1,1,640,640); BGR -> RGB (1,3,640,640) như lúc train
    (Ultralytics đổi BGR -> RGB khi nạp ảnh)."""
    if lb.ndim == 2:
        return (lb.astype(np.float32) / 255.0)[None, None]
    return np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0


def nms(boxes, iou_thr):
    """Greedy NMS: sắp conf giảm dần, bỏ box có IoU > iou_thr với box đã giữ. -> chỉ số giữ lại."""
    order = np.argsort(-boxes[:, 4], kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-12)
        order = rest[iou <= iou_thr]
    return np.array(keep, int)


def decode_yolo(out0, r, left, top, conf=C.STAGE2_CONF, iou=C.STAGE2_IOU, max_det=C.STAGE2_MAX_DET):
    """output0 (1,5,8400): cx,cy,w,h (px khung letterbox) + score -> (N,5) x1,y1,x2,y2,conf ảnh gốc."""
    p = out0[0]
    m = p[4] >= conf
    cx, cy, w, h, s = (p[k][m] for k in range(5))
    cx, cy, w, h = (cx - left) / r, (cy - top) / r, w / r, h / r
    b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, s], 1).astype(np.float64)
    if not len(b):
        return b.reshape(0, 5)
    return b[nms(b, iou)[:max_det]]


@dataclass
class PipelineResult:
    corners: np.ndarray          # (4,2) góc plate trên ảnh LÀM VIỆC (sau limit_resolution), TL,TR,BR,BL
    M: np.ndarray                # ảnh làm việc -> canvas warp
    warped: np.ndarray           # plate đã warp (BGR)
    raw_boxes: np.ndarray        # (N,5) detection sau NMS, trên canvas warp
    grid: GridResult             # đúng 384 well (chế độ tay: rows x cols)
    classes: np.ndarray = None   # (384,) class id
    probs: np.ndarray = None     # (384,K) xác suất (nếu model có)
    extra: dict = field(default_factory=dict)
    image_scale: tuple = (1.0, 1.0)   # (sx, sy): px ảnh làm việc = px ảnh đưa vào * scale (limit_resolution)


class OnnxPipeline:
    def __init__(self, weights_dir, template=None):
        wd = Path(weights_dir)
        self.s1 = _session(wd / C.ONNX_STAGE1)
        self.s2 = _session(wd / C.ONNX_STAGE2)
        self.s3 = _session(wd / C.ONNX_STAGE3) if (wd / C.ONNX_STAGE3).is_file() else None
        meta = wd / "stage3_meta.json"
        # Không có meta = model app cũ (weights/app_v1): ExtraTrees trên đặc trưng app_v1, không hệ số class
        self.s3_meta = json.loads(meta.read_text()) if meta.is_file() else {"family": "trees", "feature_set": "app_v1"}
        # Bộ release tự chứa template lưới (bước 40) -> chạy được ngoài repo (vd. plugin napari)
        tpl = wd / C.GRID_TEMPLATE_JSON.name
        self.template = template or GridTemplate.load(tpl if tpl.is_file() else C.GRID_TEMPLATE_JSON)
        # Số kênh input theo chính file ONNX (1 = gray như app; 3 = bản thí nghiệm ảnh màu)
        self.s1_ch = int(self.s1.get_inputs()[0].shape[1])
        self.s2_ch = int(self.s2.get_inputs()[0].shape[1])

    def stage1(self, img_bgr):
        s = self.s1
        x, T, wh = stage1_input(img_bgr, in_ch=self.s1_ch)
        return stage1_corners(s.run(None, {s.get_inputs()[0].name: x})[0], T, wh)

    def stage2(self, warped_bgr, stretch=None):
        g = to_gray(warped_bgr) if self.s2_ch == 1 else warped_bgr
        if stretch:
            g = contrast_stretch(g, stretch)
        g, r, left, top = letterbox(g)
        x = yolo_tensor(g)
        s = self.s2
        out0 = s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: x})[0]
        return decode_yolo(out0, r, left, top)

    def stage2_grid(self, warped_bgr, grid_fn):
        """YOLO -> grid_fn(raw) -> GridResult; nếu lưới phải nội suy > C.STAGE2_RETRY_INTERP_FRAC số ô (ảnh tối / tương
        phản thấp): chạy lại YOLO trên ảnh kéo giãn tương phản, giữ kết quả khớp nhiều ô hơn (hoà -> bản gốc).
        -> (raw, grid, stretched: bool)"""
        raw = self.stage2(warped_bgr)
        grid = grid_fn(raw)
        if grid.n_interpolated > C.STAGE2_RETRY_INTERP_FRAC * len(grid.boxes):
            raw2 = self.stage2(warped_bgr, stretch=C.STAGE2_RETRY_STRETCH)
            grid2 = grid_fn(raw2)
            if grid2.detected.sum() > grid.detected.sum():
                return raw2, grid2, True
        return raw, grid, False

    def stage3(self, warped_bgr, boxes, info=None):
        """-> (class id (N,), xác suất (N,3)). Dự đoán = argmax(prob * class_prob_weights) nếu meta có hệ số.
        CNN: plate tối -> crop được chuẩn hoá độ sáng (plate_gain); info (dict, tuỳ chọn) nhận "stage3_gain"."""
        meta, s = self.s3_meta, self.s3
        gain = 1.0
        if meta["family"] == "cnn":
            crops = np.stack([well_crop64(warped_bgr, b) for b in boxes])
            gain = plate_gain(crops)
            probs = s.run(None, {"input": crops_to_array(crops, meta["in_ch"], gain)})[0]
        else:
            X = extract_features(warped_bgr, boxes, meta["feature_set"]).astype(np.float32)
            outs = s.run(None, {s.get_inputs()[0].name: X})
            probs = outs[1]
        if info is not None:
            info["stage3_gain"] = gain
        w = meta.get("class_prob_weights", [1.0] * probs.shape[1])
        return np.argmax(probs * np.asarray(w)[None], 1), probs

    def run(self, img_bgr, corners=None, classify=True, anchors=None, counts=None, refine=True, rotation=0):
        """Ảnh chụp -> limit_resolution (như app) -> 3 stage. Toạ độ vào / ra theo ảnh LÀM VIỆC (res.image_scale).
        corners: góc có sẵn (vd. góc GT, hoặc góc user chỉnh tay trên app) -> bỏ qua Stage 1.
        anchors (3,4) hoặc (4,4) + counts (n12, n13): chế độ tay Stage 2 như app — lưới 16x24 và refine -> lai với
        YOLO, còn lại -> thuần hình học (không chạy YOLO).
        rotation: số lần xoay plate sau warp 90° theo chiều kim đồng hồ (nút "Rotate 90°" của app); res.corners
        vẫn là TL, TR, BR, BL trên ảnh gốc, res.M đã gồm phép xoay."""
        h0, w0 = img_bgr.shape[:2]
        img_bgr = limit_resolution(img_bgr)
        scale = (img_bgr.shape[1] / w0, img_bgr.shape[0] / h0)
        corners = self.stage1(img_bgr) if corners is None else order_corners(corners)
        warped, M, winfo = canonical_warp(img_bgr, corners, rotation=rotation)
        h, w = warped.shape[:2]
        stretched = False
        if anchors is None:
            raw, grid, stretched = self.stage2_grid(warped, lambda d: complete_grid(d, w, h, self.template))
        elif refine and is_hybrid_counts(*counts):
            raw, grid, stretched = self.stage2_grid(
                warped, lambda d: grid_from_anchors_refined(d, w, h, self.template, anchors, *counts))
        else:
            raw = np.zeros((0, 5))
            grid = grid_from_anchors(anchors, *counts)
        res = PipelineResult(corners, M, warped, raw, grid, image_scale=scale,
                             extra={"stage2_stretched": stretched, "rotation": winfo["rotation"]})
        if classify and self.s3 is not None:
            res.classes, res.probs = self.stage3(warped, grid.boxes, res.extra)
        return res
