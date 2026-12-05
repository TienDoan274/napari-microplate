"""Hình học dùng chung: sắp thứ tự góc, warp plate về khung chuẩn, biến đổi điểm.

`canonical_warp` là phép warp DUY NHẤT của pipeline — dùng để sinh data Stage 2/3 (từ góc GT
có jitter) và lúc inference (từ góc Stage 1 dự đoán). App mobile port y hệt hàm này.
"""
import math

import cv2
import numpy as np

from acam import config as C


def round_half_up(x):
    """Làm tròn .5 lên (giống `round()` của Dart với số dương; Python round() là banker's)."""
    return int(math.floor(x + 0.5))


def order_corners(pts):
    """4 điểm bất kỳ -> TL,TR,BR,BL theo vị trí trong ảnh (2 điểm trên cùng theo y, rồi theo x)."""
    pts = [tuple(map(float, p)) for p in pts]
    by_y = sorted(pts, key=lambda p: p[1])
    top = sorted(by_y[:2], key=lambda p: p[0])
    bot = sorted(by_y[2:], key=lambda p: p[0])
    return np.array([top[0], top[1], bot[1], bot[0]], np.float64)


def canonical_warp_params(corners, margin=C.PLATE_MARGIN, rotation=0):
    """Góc plate (px, thứ tự bất kỳ) -> (M 3x3, (out_w, out_h), info).

    Plate được nắn thành chữ nhật plate_w x plate_h (trung bình 2 cạnh đối), đặt lùi vào
    pad = margin*plate mỗi phía trên canvas (1+2*margin) lần kích thước plate.
    rotation: số lần xoay ảnh ra 90° THEO CHIỀU KIM ĐỒNG HỒ (lấy mod 4; app: nút "Rotate 90°" ở Stage 1).
    Làm bằng cách dịch vòng thứ tự 4 góc trước khi tính ma trận -> vẫn chỉ 1 lần nội suy; k = 1: góc trên-trái
    của ảnh ra là góc dưới-trái (BL) của plate trên ảnh gốc.
    """
    k = int(rotation) % 4
    o = np.roll(order_corners(corners), k, axis=0)
    plate_w = round_half_up((np.linalg.norm(o[1] - o[0]) + np.linalg.norm(o[2] - o[3])) / 2)
    plate_h = round_half_up((np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2)
    out_w = round_half_up(plate_w * (1 + 2 * margin))
    out_h = round_half_up(plate_h * (1 + 2 * margin))
    pad_x = round_half_up(plate_w * margin)
    pad_y = round_half_up(plate_h * margin)
    dst = np.array([[pad_x, pad_y],
                    [pad_x + plate_w - 1, pad_y],
                    [pad_x + plate_w - 1, pad_y + plate_h - 1],
                    [pad_x, pad_y + plate_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(o.astype(np.float32), dst)
    info = {"plate_w": plate_w, "plate_h": plate_h, "pad_x": pad_x, "pad_y": pad_y, "rotation": k}
    return M, (out_w, out_h), info


def canonical_warp(img, corners, margin=C.PLATE_MARGIN, rotation=0):
    """Warp ảnh (gray/BGR) về plate chuẩn; ngoài ảnh gốc = 0 (đen). -> (warped, M, info)."""
    M, size, info = canonical_warp_params(corners, margin, rotation)
    warped = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, M, info


def transform_points(pts, M):
    """(N,2) điểm qua ma trận 3x3 (hoặc 2x3)."""
    M = np.asarray(M, np.float64)
    if M.shape == (2, 3):
        M = np.vstack([M, [0, 0, 1]])
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, M).reshape(-1, 2)


def plate_rect_from_canvas(img_w, img_h, margin=C.PLATE_MARGIN):
    """Kích thước canvas warp -> khung plate (pad_x, pad_y, plate_w, plate_h) (xấp xỉ ±1px)."""
    plate_w = img_w / (1 + 2 * margin)
    plate_h = img_h / (1 + 2 * margin)
    return plate_w * margin, plate_h * margin, plate_w, plate_h
