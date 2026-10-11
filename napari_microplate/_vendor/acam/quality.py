"""Kiểm tra chất lượng kết quả tự động -> danh sách mã cảnh báo (app hiện chip "nên kiểm tra / chỉnh tay").

Không chặn pipeline: Stage 1 luôn ra 4 góc, Stage 2 luôn ra đủ ô — cảnh báo chỉ gợi ý user mở chế độ tay.
Ngưỡng ở acam/config.py (QC_*), app đọc qua pipeline_config.json mục "quality"; `lib/utils/plate_geometry.dart`
port y hệt các hàm ở đây. Ngưỡng được chọn bằng pipelines/43_eval_manual_fallback.py.
"""
import numpy as np

from acam import config as C
from acam.geometry import order_corners


def quad_metrics(corners, img_w, img_h):
    """4 góc (bất kỳ thứ tự) -> dict: aspect (cạnh dài/ngắn), area_frac, min/max góc trong (độ), convex."""
    q = order_corners(np.asarray(corners, np.float64))
    e = np.roll(q, -1, 0) - q                                     # cạnh i: q[i] -> q[i+1]
    cross = e[:, 0] * np.roll(e, -1, 0)[:, 1] - e[:, 1] * np.roll(e, -1, 0)[:, 0]
    convex = bool((cross > 0).all() or (cross < 0).all())
    ang = []
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosv = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        ang.append(float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))))
    x, y = q[:, 0], q[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return {"aspect": float(max(w, h) / max(min(w, h), 1e-12)), "area_frac": area / float(img_w * img_h),
            "min_angle": min(ang), "max_angle": max(ang), "convex": convex}


def stage1_warnings(m):
    """dict từ quad_metrics -> mã cảnh báo."""
    out = []
    if not m["convex"]:
        out.append("not_convex")
    if m["min_angle"] < C.QC_S1_ANGLE_RANGE_DEG[0] or m["max_angle"] > C.QC_S1_ANGLE_RANGE_DEG[1]:
        out.append("angle")
    if m["area_frac"] < C.QC_S1_MIN_AREA_FRAC:
        out.append("small_area")
    if not C.QC_S1_ASPECT_RANGE[0] <= m["aspect"] <= C.QC_S1_ASPECT_RANGE[1]:
        out.append("aspect")
    return out


def stage2_warnings(grid, geometric=False):
    """GridResult -> mã cảnh báo: tỉ lệ ô nội suy / box bị snap (tự động hoặc lai; bỏ qua khi geometric = lưới
    thuần hình học không dùng YOLO) + ảnh độ phân giải thấp (bước lưới < QC_S2_MIN_PITCH_PX px, mọi chế độ)."""
    n = len(grid.boxes)
    out = []
    if not geometric and grid.n_interpolated / n > C.QC_S2_MAX_INTERP_FRAC:
        out.append("many_interpolated")
    if not geometric and grid.snapped is not None and grid.snapped.sum() / n > C.QC_S2_MAX_SNAP_FRAC:
        out.append("many_snapped")
    if grid.pitch < C.QC_S2_MIN_PITCH_PX:
        out.append("low_resolution")
    return out
