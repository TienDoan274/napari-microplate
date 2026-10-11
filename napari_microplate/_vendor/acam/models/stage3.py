"""Stage 3 — crop well + trích đặc trưng. Dùng CHUNG cho build data, train, inference và app.

Crop chuẩn: bbox nới 5% -> resize 64x64 INTER_AREA (BGR uint8) — `well_crop64`.
Bộ đặc trưng (tên được lưu trong bundle model để train và infer không bao giờ lệch nhau), tính trên crop 64x64:
  gray64 : gray 64x64 flatten /255                                        -> 4096
  color  : BGR 16x16 (INTER_AREA) /255                                     -> 768
           + histogram 16 bin của H (0..180), S, V (0..256) chia số pixel  -> 48
           + mean, std của H/180, S/255, V/255 vùng giữa 32x32             -> 6     (tổng 822)
Chỉ dùng phép OpenCV (cvtColor, resize) + đếm/trung bình để app port bằng dartcv4 ra kết quả giống hệt.
"""
import cv2
import numpy as np

from acam import config as C
from acam.geometry import round_half_up

S = C.STAGE3_CROP_SIZE


def crop_well(img, box, margin=C.WELL_MARGIN_RATIO):
    """Crop 1 well theo bbox (x1,y1,x2,y2) nới `margin` mỗi phía, kẹp trong ảnh. -> ảnh crop hoặc None."""
    x1, y1, x2, y2 = map(float, box[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = (x2 - x1) * (1 + 2 * margin) / 2
    hh = (y2 - y1) * (1 + 2 * margin) / 2
    H, W = img.shape[:2]
    a, b = max(0, round_half_up(cx - hw)), max(0, round_half_up(cy - hh))
    c, d = min(W, round_half_up(cx + hw)), min(H, round_half_up(cy + hh))
    if c - a < 2 or d - b < 2:
        return None
    return img[b:d, a:c]


def well_crop64(img_bgr, box, margin=C.WELL_MARGIN_RATIO, size=S):
    """Crop chuẩn của Stage 3 (train + inference + app): bbox nới 5% -> resize 64x64 INTER_AREA, BGR uint8."""
    crop = crop_well(img_bgr, box, margin)
    if crop is None:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _gray(crops):
    crops = np.ascontiguousarray(crops)
    n, s = len(crops), crops.shape[1]
    return cv2.cvtColor(crops.reshape(n * s, s, 3), cv2.COLOR_BGR2GRAY).reshape(n, s, s)


def plate_gain(crops, ref=C.STAGE3_PLATE_REF_GRAY, gmax=C.STAGE3_PLATE_GAIN_MAX):
    """Chuẩn hoá độ sáng THEO PLATE trước Stage 3: crop của 1 plate (N,S,S,3) BGR uint8 -> gain.
    Độ sáng crop = tổng gray uint8 (cv2 BGR2GRAY) / số pixel (tổng nguyên -> giống hệt app); trung vị các crop < ref
    (ảnh tối) -> gain = ref / trung vị, kẹp [1, gmax]; ảnh bình thường -> 1 (không đổi gì). ref <= 0: tắt."""
    if ref <= 0 or len(crops) == 0:
        return 1.0
    g = _gray(crops)
    med = float(np.median(g.reshape(len(g), -1).sum(1, dtype=np.int64) / g[0].size))
    return float(min(max(ref / med, 1.0), gmax)) if med > 0 else gmax


def gain_lut(gain):
    """LUT uint8 của phép nhân độ sáng: v -> min(255, floor(v * gain + 0.5)) (float64, giống hệt app)."""
    return np.minimum(np.floor(np.arange(256, dtype=np.float64) * gain + 0.5), 255).astype(np.uint8)


def apply_gain(u8, gain):
    """Mảng uint8 qua gain_lut. gain: số, hoặc (N,) — 1 gain cho mỗi ảnh theo trục đầu (eval nhiều plate một lô)."""
    if np.isscalar(gain):
        return u8 if gain == 1 else gain_lut(gain)[u8]
    gain = np.asarray(gain, np.float64)
    out = u8.copy()
    for gv in np.unique(gain):
        if gv != 1:
            s = gain == gv
            out[s] = gain_lut(gv)[u8[s]]
    return out


def crops_to_array(crops, in_ch, gain=1.0):
    """Input CNN Stage 3 (không cần torch): crops (N,64,64,3) BGR uint8 -> (N,C,64,64) float32 /255
    (C=1: gray theo cv2 BGR2GRAY; C=3: kênh B,G,R). gain (plate_gain) nhân độ sáng qua gain_lut trước khi chia 255."""
    if in_ch == 1:
        g = apply_gain(_gray(crops), gain)
        return g[:, None].astype(np.float32) / 255.0
    c = apply_gain(np.ascontiguousarray(crops), gain)
    return np.ascontiguousarray(c.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0


# ─────────────────────────────────────────────
# Đặc trưng trên lô crop (N,64,64,3) BGR uint8
# ─────────────────────────────────────────────
def _cvt(crops, code):
    n = len(crops)
    out = cv2.cvtColor(np.ascontiguousarray(crops).reshape(n * S, S, 3), code)
    return out.reshape(n, S, S, -1)


def _hist(ch, bins, vmax):
    """Histogram từng ảnh: ch (N,H,W) uint8 -> (N,bins) tỉ lệ pixel. bin = v*bins//vmax."""
    n = len(ch)
    idx = np.minimum(ch.reshape(n, -1).astype(np.int64) * bins // vmax, bins - 1)
    cnt = np.bincount((idx + bins * np.arange(n)[:, None]).ravel(), minlength=bins * n).reshape(n, bins)
    return cnt / idx.shape[1]


def feats_gray64(crops):
    return (_cvt(crops, cv2.COLOR_BGR2GRAY).reshape(len(crops), -1) / 255.0).astype(np.float32)


def feats_gray32(crops):
    g = _cvt(crops, cv2.COLOR_BGR2GRAY)[..., 0]
    return (np.stack([cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA) for x in g]).reshape(len(crops), -1)
            / 255.0).astype(np.float32)


def feats_texture(crops):
    """Kết cấu vùng giữa 48x48 (well không agar lộ cạnh/đáy): histogram 16 bin độ lớn gradient Sobel (0..400),
    mean/std gradient, phương sai Laplacian (chuẩn hoá) -> 19."""
    n = len(crops)
    g = _cvt(crops, cv2.COLOR_BGR2GRAY)[..., 0].astype(np.float32)
    feats = []
    for x in g:
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)[8:56, 8:56]
        lap = cv2.Laplacian(x, cv2.CV_32F, ksize=3)[8:56, 8:56]
        h = np.bincount(np.minimum((mag * 16 / 400).astype(np.int64), 15).ravel(), minlength=16) / mag.size
        feats.append(np.concatenate([h, [mag.mean() / 400, mag.std() / 400, lap.var() / 1e4]]))
    return np.array(feats, np.float32).reshape(n, -1)


def feats_color(crops):
    n = len(crops)
    small = np.stack([cv2.resize(c, (16, 16), interpolation=cv2.INTER_AREA) for c in crops]).reshape(n, -1) / 255.0
    hsv = _cvt(crops, cv2.COLOR_BGR2HSV)
    hist = np.concatenate([_hist(hsv[..., 0], 16, 180), _hist(hsv[..., 1], 16, 256), _hist(hsv[..., 2], 16, 256)], 1)
    c = hsv[:, S // 4:3 * S // 4, S // 4:3 * S // 4].reshape(n, -1, 3).astype(np.float64) / [180.0, 255.0, 255.0]
    return np.concatenate([small, hist, c.mean(1), c.std(1)], 1).astype(np.float32)


def _combo(*fns):
    return lambda crops: np.concatenate([f(crops) for f in fns], 1)


FEATURE_SETS = {
    "gray64": feats_gray64,
    "gray32": feats_gray32,
    "color": feats_color,
    "gray32_color": _combo(feats_gray32, feats_color),
    "gray32_color_texture": _combo(feats_gray32, feats_color, feats_texture),
    "gray64_texture": _combo(feats_gray64, feats_texture),
}


def features_app_v1(img_bgr, box):
    """Hành vi Stage 3 của app cũ (weights/app_v1): crop ĐÚNG bbox (không margin),
    resize 64x64 LINEAR, gray, flatten /255 -> 4096."""
    crop = crop_well(img_bgr, box, margin=0.0)
    if crop is None:
        return np.zeros(S * S, np.float32)
    g = cv2.cvtColor(cv2.resize(crop, (S, S), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    return (g.reshape(-1) / 255.0).astype(np.float32)


def extract_features(img_bgr, boxes, feature_set):
    """Đặc trưng cho từng bbox trên ảnh plate đã warp."""
    if feature_set == "app_v1":
        return np.stack([features_app_v1(img_bgr, b) for b in boxes])
    crops = np.stack([well_crop64(img_bgr, b) for b in boxes])
    return FEATURE_SETS[feature_set](crops)


def rotations(crops, ks=(0, 1, 2, 3)):
    """Mở rộng lô crop theo các hướng xoay k*90° -> (crops_xoay, chỉ số crop gốc, k)."""
    parts = [np.rot90(crops, k, axes=(1, 2)) for k in ks]
    idx = np.tile(np.arange(len(crops)), len(ks))
    return np.ascontiguousarray(np.concatenate(parts)), idx, np.repeat(ks, len(crops))


def predict_with_weights(probs, weights):
    """argmax(probs * weights) — hệ số từng class tinh chỉnh trên val (lưu trong bundle / pipeline_config)."""
    return np.argmax(probs * np.asarray(weights)[None, :], 1)
