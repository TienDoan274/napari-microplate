"""Lưới well 16x24: template + hoàn thiện ĐÚNG 384 well từ detection của Stage 2.

Ý tưởng: tâm các well nằm trên lưới đều -> ảnh của lưới số nguyên (c, r) qua một homography H.
  1. H ban đầu lấy từ template (vị trí 4 well góc A1/A24/P24/P1 trong khung plate đã warp,
     học từ plate train), rồi căn thô: chỉnh tỉ lệ theo pitch thật của detection + căn pha lưới
     (bù lệch < 1 ô do sai số Stage 1) — `coarse_align`.
  2. Lặp: ghép detection <-> nút lưới (greedy mutual-nearest, có gate theo pitch), fit lại
     (vòng đầu affine, sau đó homography) bằng least squares trên mọi cặp đã ghép; rồi lặp tiếp ở
     gate cuối tới khi số cặp ghép không tăng (GRID_MAX_REFINE).
  3. Thử dịch cả lưới ±1 hàng/cột, giữ phương án ghép được nhiều nhất (chống lệch nguyên 1 ô).
  4. Kết quả: 384 box. Nút ghép được -> box YOLO; nút thiếu -> nội suy từ lưới (interpolated);
     detection không ghép được (FP) bị loại.

Chế độ tay trên app (khi tự động sai): 3 box user vẽ ① đầu-trái, ② đầu-phải cùng hàng, ③ cuối-trái cùng cột
(+ tuỳ chọn box ④ ở góc đối diện ①) + số well mỗi chiều -> `anchor_homography` (3 box: affine dạng đóng;
4 box: homography qua 4 điểm, theo được phối cảnh còn lại sau warp). Lưới 16x24: dùng làm H ban đầu cho complete_grid
(lai với YOLO, `grid_from_anchors_refined`); kích thước khác hoặc tắt YOLO: `grid_from_anchors` (thuần hình học).

Thứ tự kết quả là thứ tự lưới (r, c) hàng-trước: với ảnh plate nằm ngang đúng chiều (như ảnh gốc
*_DET.tif) thì idx = r*24 + c trùng A1..P24 — CHỈ dùng điều này khi gán nhãn/eval, app không cần.
Mọi phép tính cố ý đơn giản (least squares 8 ẩn, greedy) để port sang Dart ra kết quả giống hệt.
"""
import json
from dataclasses import dataclass

import numpy as np

from acam import config as C
from acam.geometry import canonical_warp_params, plate_rect_from_canvas, transform_points

# Toạ độ lưới (c, r) của 384 well theo idx (hàng trước)
LATTICE = np.array([(c, r) for r in range(C.ROWS) for c in range(C.COLS)], np.float64)
LATTICE_CENTER = np.array([(C.COLS - 1) / 2, (C.ROWS - 1) / 2], np.float64)
CENTER_DIST = np.linalg.norm(LATTICE - LATTICE_CENTER, axis=1)   # khoảng cách (ô) từ mỗi nút tới tâm lưới
# 4 well góc: A1, A24, P24, P1
CORNER_LATTICE = np.array([[0, 0], [C.COLS - 1, 0], [C.COLS - 1, C.ROWS - 1], [0, C.ROWS - 1]], np.float64)


# ─────────────────────────────────────────────
# Homography least squares (h33 = 1, chuẩn hoá Hartley)
# ─────────────────────────────────────────────
def _normalize(p):
    m = p.mean(0)
    d = np.sqrt(((p - m) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    return (p - m) * s, T


def fit_homography(src, dst):
    """H (3x3) sao cho dst ≈ H·src, least squares trên N >= 4 cặp điểm."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    one, zero = np.ones_like(x), np.zeros_like(x)
    A = np.empty((2 * len(s), 8))
    A[0::2] = np.stack([x, y, one, zero, zero, zero, -u * x, -u * y], 1)
    A[1::2] = np.stack([zero, zero, zero, x, y, one, -v * x, -v * y], 1)
    b = np.empty(2 * len(s))
    b[0::2], b[1::2] = u, v
    h = np.linalg.lstsq(A, b, rcond=None)[0]
    Hn = np.append(h, 1.0).reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def fit_affine(src, dst):
    """Affine (6 ẩn) least squares, dst ≈ A·src — ít bậc tự do hơn homography, dùng ở vòng ghép đầu."""
    src = np.asarray(src, np.float64)
    X = np.concatenate([src, np.ones((len(src), 1))], 1)
    P = np.linalg.lstsq(X, np.asarray(dst, np.float64), rcond=None)[0]   # (3,2)
    return np.vstack([P.T, [0, 0, 1]])


def apply_h(H, pts):
    return transform_points(pts, H)


def lattice_pitch(nodes):
    """Khoảng cách tâm-tâm trung bình giữa 2 well kề nhau (px)."""
    g = nodes.reshape(C.ROWS, C.COLS, 2)
    dx = np.linalg.norm(np.diff(g, axis=1), axis=2).mean()
    dy = np.linalg.norm(np.diff(g, axis=0), axis=2).mean()
    return float((dx + dy) / 2)


def match_greedy(nodes, centers, gate):
    """Ghép 1-1 nút lưới <-> detection: xét cặp gần nhất trước, bỏ cặp xa hơn `gate`.
    -> (node_idx, det_idx) hai mảng cùng độ dài."""
    if len(centers) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    D = np.linalg.norm(nodes[:, None, :] - centers[None, :, :], axis=2)
    ni, dj = np.nonzero(D < gate)
    order = np.argsort(D[ni, dj], kind="stable")
    used_n = np.zeros(len(nodes), bool)
    used_d = np.zeros(len(centers), bool)
    out_n, out_d = [], []
    for k in order:
        i, j = ni[k], dj[k]
        if not used_n[i] and not used_d[j]:
            used_n[i] = used_d[j] = True
            out_n.append(i)
            out_d.append(j)
    return np.array(out_n, int), np.array(out_d, int)


# ─────────────────────────────────────────────
# Template
# ─────────────────────────────────────────────
@dataclass
class GridTemplate:
    """Tâm 4 well góc A1, A24, P24, P1 chuẩn hoá theo khung plate đã warp:
    u = (x - pad_x) / plate_w (dọc cạnh 24 well), v = (y - pad_y) / plate_h (dọc cạnh 16 well)."""
    corners_uv: np.ndarray   # (4,2)

    def to_json(self, extra=None):
        return {"corners_uv": np.round(self.corners_uv, 6).tolist(),
                "order": ["A1", "A24", "P24", "P1"], **(extra or {})}

    @classmethod
    def from_json(cls, d):
        return cls(np.array(d["corners_uv"], np.float64))

    @classmethod
    def load(cls, path=C.GRID_TEMPLATE_JSON):
        return cls.from_json(json.loads(path.read_text()))


def plate_grid_uv(plate, margin=C.PLATE_MARGIN):
    """Tâm 384 well GT của 1 plate trong toạ độ (u,v) của khung plate đã warp từ góc GT."""
    M, _, info = canonical_warp_params(plate.corners, margin)
    w = transform_points(plate.well_centers, M)
    return np.stack([(w[:, 0] - info["pad_x"]) / info["plate_w"],
                     (w[:, 1] - info["pad_y"]) / info["plate_h"]], 1)


def compute_template(plates, margin=C.PLATE_MARGIN):
    """Trung bình vị trí 4 well góc (qua fit homography trên cả 384 well) trên các plate cho trước.
    -> (GridTemplate, stats) với stats gồm độ lệch giữa các plate và sai số fit lưới (px)."""
    corners, resid_px = [], []
    for p in plates:
        uv = plate_grid_uv(p, margin)
        H = fit_homography(LATTICE, uv)
        corners.append(apply_h(H, CORNER_LATTICE))
        M, _, info = canonical_warp_params(p.corners, margin)
        res = (apply_h(H, LATTICE) - uv) * [info["plate_w"], info["plate_h"]]
        resid_px.append(np.linalg.norm(res, axis=1).mean())
    corners = np.array(corners)
    stats = {"n_plates": len(plates),
             "corners_uv_std": np.round(corners.std(0), 6).tolist(),
             "lattice_fit_residual_px_mean": float(np.mean(resid_px)),
             "lattice_fit_residual_px_max": float(np.max(resid_px))}
    return GridTemplate(corners.mean(0)), stats


def initial_homography(template, img_w, img_h, margin=C.PLATE_MARGIN):
    """H lưới -> px trên canvas warp, chỉ từ template. Canvas dọc -> cạnh 24 well theo trục y."""
    pad_x, pad_y, pw, ph = plate_rect_from_canvas(img_w, img_h, margin)
    u, v = template.corners_uv[:, 0], template.corners_uv[:, 1]
    if img_w >= img_h:
        dst = np.stack([pad_x + u * pw, pad_y + v * ph], 1)
    else:
        dst = np.stack([pad_x + v * pw, pad_y + u * ph], 1)
    return fit_homography(CORNER_LATTICE, dst)


# ─────────────────────────────────────────────
# Hoàn thiện lưới
# ─────────────────────────────────────────────
@dataclass
class GridResult:
    boxes: np.ndarray        # (384,4) x1,y1,x2,y2 theo thứ tự lưới
    conf: np.ndarray         # (384,) conf YOLO, 0 nếu nội suy
    detected: np.ndarray     # (384,) bool — nút ghép được với 1 detection
    det_index: np.ndarray    # (384,) chỉ số detection gốc, -1 nếu nội suy
    H: np.ndarray            # lưới (c,r) -> px
    pitch: float
    n_det: int               # số detection đầu vào
    shift: tuple             # (dc, dr) đã áp dụng ở bước dịch lưới
    snapped: np.ndarray = None   # (384,) bool — có detection nhưng lệch > GRID_SNAP_TOL pitch -> dùng vị trí lưới
    rows: int = C.ROWS       # kích thước lưới (khác 16x24 chỉ khi sinh tay: grid_from_anchors)
    cols: int = C.COLS

    @property
    def centers(self):
        return (self.boxes[:, :2] + self.boxes[:, 2:]) / 2

    @property
    def n_interpolated(self):
        return int((~self.detected).sum())

    @property
    def n_dropped(self):
        """Số detection bị loại (không thuộc nút lưới nào)."""
        return self.n_det - int(self.detected.sum())


def _match_on(H, centers, gate_k, shift=(0, 0)):
    nodes = apply_h(H, LATTICE + shift)
    ni, dj = match_greedy(nodes, centers, gate_k * lattice_pitch(nodes))
    return nodes, ni, dj


def _lattice_op(H, scale=1.0, shift=(0.0, 0.0)):
    """H ∘ (dịch shift rồi co giãn `scale` quanh tâm lưới), tất cả trong toạ độ lưới (c, r)."""
    cx, cy = (C.COLS - 1) / 2, (C.ROWS - 1) / 2
    A = np.array([[scale, 0, cx - scale * cx + shift[0]], [0, scale, cy - scale * cy + shift[1]], [0, 0, 1]], np.float64)
    return H @ A


def coarse_align(H, centers, conf=None):
    """Bù sai lệch lớn của lưới ban đầu (Stage 1 lệch tới ~1 pitch) trước khi ghép:
    1. tỉ lệ: pitch thật = trung vị khoảng cách hàng xóm gần nhất giữa các detection;
    2. pha: toạ độ lưới của detection (qua H^-1) có phần lẻ ~ hằng số = độ lệch -> trung bình vòng tròn
       của phần lẻ từng trục (bền với FP rải rác). Phần nguyên (lệch cả ô) để bước dịch ±1 ô xử lý.
       Chỉ dùng detection trong GRID_PHASE_RADIUS ô quanh tâm lưới (đủ 16 cái; không thì cả lưới): plate warp
       xiên / méo phối cảnh (góc Stage 1 lệch) có pha đổi dần ra mép, trung bình cả lưới lệch tới nửa ô."""
    if len(centers) < 16:
        return H
    D = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    np.fill_diagonal(D, np.inf)
    s = float(np.clip(np.median(D.min(1)) / lattice_pitch(apply_h(H, LATTICE)), *C.COARSE_SCALE_CLIP))
    H = _lattice_op(H, scale=s)
    mc = C.COARSE_MIN_CONF
    use = centers if conf is None or (conf >= mc).sum() < 50 else centers[conf >= mc]
    u = apply_h(np.linalg.inv(H), use)
    inside = (u[:, 0] > -1) & (u[:, 0] < C.COLS) & (u[:, 1] > -1) & (u[:, 1] < C.ROWS)
    if inside.sum() < 16:
        return H
    near = inside & (np.linalg.norm(u - LATTICE_CENTER, axis=1) <= C.GRID_PHASE_RADIUS)
    if near.sum() >= 16:
        inside = near
    ang = 2 * np.pi * (u[inside] - np.round(u[inside]))
    shift = np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) / (2 * np.pi)
    return _lattice_op(H, shift=tuple(shift))


def grow_from_center(H, centers, gate, radii=C.GRID_GROW_RADII, homography_from=C.GRID_GROW_HOMOGRAPHY):
    """Ghép lan từ tâm: mỗi vòng chỉ ghép các nút lưới trong bán kính `rad` ô quanh tâm rồi fit lại (affine; từ
    bán kính homography_from: homography). Lưới template sai ít nhất ở tâm và sai dần ra mép (plate warp xiên /
    phối cảnh khi góc Stage 1 lệch): ghép cả lưới ngay sẽ khớp nhầm well bên cạnh ở mép và hội tụ về lưới lệch
    1 cột ở một đầu plate. Lan dần để lưới bắt đúng độ xiên trước khi ra tới mép."""
    for rad in radii:
        sel = np.where(CENTER_DIST <= rad)[0]
        full = apply_h(H, LATTICE)
        ni, dj = match_greedy(full[sel], centers, gate * lattice_pitch(full))
        homog = rad >= homography_from
        if len(ni) >= (12 if homog else 8):
            H = (fit_homography if homog else fit_affine)(LATTICE[sel[ni]], centers[dj])
    return H


def complete_grid(boxes, img_w, img_h, template, margin=C.PLATE_MARGIN, gates=C.GRID_GATES, snap_tol=C.GRID_SNAP_TOL,
                  max_refine=C.GRID_MAX_REFINE, H0=None, box_wh=None):
    """boxes (N,5) x1,y1,x2,y2,conf trên canvas warp -> GridResult đúng 384 well.
    H0: lưới ban đầu có sẵn (chế độ tay: anchor_homography) -> bỏ template + căn thô, phần còn lại giữ nguyên.
    box_wh: (w, h) box khi không ghép được detection nào (mặc định 0.8 pitch)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    if H0 is None:
        H = coarse_align(initial_homography(template, img_w, img_h, margin), centers, boxes[:, 4])
        H = grow_from_center(H, centers, gates[0])
    else:
        H = np.asarray(H0, np.float64)

    for k, g in enumerate(gates):   # vòng đầu fit affine (khó bị bẻ cong bởi cặp ghép sai), sau đó homography
        _, ni, dj = _match_on(H, centers, g)
        if len(ni) >= 8:
            H = (fit_affine if k == 0 else fit_homography)(LATTICE[ni], centers[dj])
    prev = -1
    for _ in range(max_refine):     # lặp tiếp ở gate cuối tới khi số cặp ghép không tăng
        _, ni, dj = _match_on(H, centers, gates[-1])
        if len(ni) <= prev or len(ni) < 8:
            break
        prev = len(ni)
        H = fit_homography(LATTICE[ni], centers[dj])

    # Dịch cả lưới ±1 ô nếu ghép được nhiều hơn (hoà thì giữ nguyên vị trí)
    best, best_shift = -1, (0, 0)
    for dr in (0, -1, 1):
        for dc in (0, -1, 1):
            _, ni, _ = _match_on(H, centers, gates[-1], (dc, dr))
            if len(ni) > best:
                best, best_shift = len(ni), (dc, dr)
    if best_shift != (0, 0):
        H = H @ np.array([[1, 0, best_shift[0]], [0, 1, best_shift[1]], [0, 0, 1]], np.float64)
        _, ni, dj = _match_on(H, centers, gates[-1])
        if len(ni) >= 8:
            H = fit_homography(LATTICE[ni], centers[dj])

    nodes, ni, dj = _match_on(H, centers, gates[-1])
    pitch = lattice_pitch(nodes)
    if len(dj):
        bw = float(np.median(boxes[dj, 2] - boxes[dj, 0]))
        bh = float(np.median(boxes[dj, 3] - boxes[dj, 1]))
    elif box_wh is not None:
        bw, bh = float(box_wh[0]), float(box_wh[1])
    else:
        bw = bh = 0.8 * pitch

    out = np.concatenate([nodes - [bw / 2, bh / 2], nodes + [bw / 2, bh / 2]], 1)
    conf = np.zeros(C.N_WELLS)
    detected = np.zeros(C.N_WELLS, bool)
    det_index = np.full(C.N_WELLS, -1, int)
    snapped = np.zeros(C.N_WELLS, bool)
    close = np.linalg.norm(centers[dj] - nodes[ni], axis=1) < snap_tol * pitch
    out[ni[close]] = boxes[dj[close], :4]      # box YOLO tốt: giữ nguyên; box lệch: giữ vị trí lưới
    snapped[ni[~close]] = True
    conf[ni] = boxes[dj, 4]
    detected[ni] = True
    det_index[ni] = dj
    return GridResult(out, conf, detected, det_index, H, pitch, len(boxes), best_shift, snapped)


# ─────────────────────────────────────────────
# Chế độ tay (app): lưới từ 3 box ① đầu-trái, ② đầu-phải cùng hàng, ③ cuối-trái cùng cột (+ ④ góc đối diện ①)
# ─────────────────────────────────────────────
def is_hybrid_counts(n12, n13):
    """Số well nhập tay đúng lưới 16x24 (hướng nào cũng được) -> tinh chỉnh được bằng YOLO + complete_grid."""
    return (n12, n13) in ((C.COLS, C.ROWS), (C.ROWS, C.COLS))


def anchor_centers_wh(anchor_boxes):
    """(K,4) x1,y1,x2,y2 (K = 3 hoặc 4) -> tâm (K,2), (w, h) trung bình."""
    b = np.asarray(anchor_boxes, np.float64).reshape(-1, 4)
    if len(b) not in (3, 4):
        raise ValueError(f"can 3 hoac 4 box tay, nhan {len(b)}")
    return (b[:, :2] + b[:, 2:]) / 2, (float((b[:, 2] - b[:, 0]).mean()), float((b[:, 3] - b[:, 1]).mean()))


def anchor_lattice_corners(n12, n13, k):
    """-> (toạ độ lưới (c, r) của k box đầu trong ①②③④, cols, rows).
    n12 = số well từ ① tới ② (kể cả 2 đầu), n13 = từ ① tới ③.
    Trục c của lattice là trục có COLS well, như LATTICE / initial_homography: nếu (n12, n13) == (ROWS, COLS)
    (plate dọc) thì c chạy theo ①→③, r theo ①→② — nhờ vậy thứ tự box giống chế độ tự động.
    Kích thước khác: c theo ①→② (cols = n12), r theo ①→③ (rows = n13). ④ luôn là góc (cols-1, rows-1)."""
    if (n12, n13) == (C.ROWS, C.COLS):
        cols, rows = n13, n12
        corn = [[0, 0], [0, rows - 1], [cols - 1, 0], [cols - 1, rows - 1]]
    else:
        cols, rows = n12, n13
        corn = [[0, 0], [cols - 1, 0], [0, rows - 1], [cols - 1, rows - 1]]
    return np.array(corn[:k], np.float64), cols, rows


def anchor_homography(anchor_boxes, n12, n13):
    """-> (H, cols, rows): H lưới (c, r) -> px trên canvas warp.
    3 box: affine dạng đóng (well cách đều, lưới hình bình hành). 4 box: homography qua đúng 4 tâm box."""
    c, _ = anchor_centers_wh(anchor_boxes)
    corn, cols, rows = anchor_lattice_corners(n12, n13, len(c))
    if len(c) == 4:
        return fit_homography(corn, c), cols, rows
    if (n12, n13) == (C.ROWS, C.COLS):
        ex, ey = (c[2] - c[0]) / (cols - 1), (c[1] - c[0]) / (rows - 1)
    else:
        ex, ey = (c[1] - c[0]) / (cols - 1), (c[2] - c[0]) / (rows - 1)
    H = np.array([[ex[0], ey[0], c[0, 0]], [ex[1], ey[1], c[0, 1]], [0, 0, 1]], np.float64)
    return H, cols, rows


def affine_pitch(H):
    """Bước lưới (px) của H affine lưới -> px: trung bình độ dài 2 vector trục."""
    return float((np.hypot(H[0, 0], H[1, 0]) + np.hypot(H[0, 1], H[1, 1])) / 2)


def anchor_grid_pitch(H, cols, rows, k):
    """Bước lưới (px) của lưới tay. 3 box (affine): affine_pitch như trước; 4 box (homography): trung bình
    khoảng cách 2 nút kề nhau của lưới rows x cols qua H (như lattice_pitch)."""
    if k == 3:
        return affine_pitch(H)
    lat = np.array([(cc, r) for r in range(rows) for cc in range(cols)], np.float64)
    g = apply_h(H, lat).reshape(rows, cols, 2)
    dx = np.linalg.norm(np.diff(g, axis=1), axis=2).mean()
    dy = np.linalg.norm(np.diff(g, axis=0), axis=2).mean()
    return float((dx + dy) / 2)


def grid_from_anchors(anchor_boxes, n12, n13):
    """Thuần hình học: rows x cols box, tâm = H·(c, r), kích thước = trung bình các box tay.
    Thứ tự hàng-trước theo lattice (như complete_grid). detected = False toàn bộ."""
    H, cols, rows = anchor_homography(anchor_boxes, n12, n13)
    c, (bw, bh) = anchor_centers_wh(anchor_boxes)
    lat = np.array([(cc, r) for r in range(rows) for cc in range(cols)], np.float64)
    nodes = apply_h(H, lat)
    n = rows * cols
    pitch = anchor_grid_pitch(H, cols, rows, len(c))
    out = np.concatenate([nodes - [bw / 2, bh / 2], nodes + [bw / 2, bh / 2]], 1)
    return GridResult(out, np.zeros(n), np.zeros(n, bool), np.full(n, -1, int), H, pitch, 0, (0, 0),
                      np.zeros(n, bool), rows, cols)


def snap_anchors(anchor_boxes, boxes, pitch, gate=C.GRID_GATES[0]):
    """Mỗi box tay -> box YOLO có tâm gần nhất nếu cách < gate * pitch (user vẽ lệch vài px, YOLO chính xác ~1 px).
    Sai số box tay bị khuếch đại khi ngoại suy ra xa (tới ~23 lần bước lưới) nên phải hút về detection trước."""
    a = np.asarray(anchor_boxes, np.float64).reshape(-1, 4).copy()
    boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
    if not len(boxes):
        return a
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    for k in range(len(a)):
        d = np.linalg.norm(centers - (a[k, :2] + a[k, 2:]) / 2, axis=1)
        j = int(np.argmin(d))
        if d[j] < gate * pitch:
            a[k] = boxes[j, :4]
    return a


def grid_from_anchors_refined(boxes, img_w, img_h, template, anchor_boxes, n12, n13):
    """Lai: các box tay hút về YOLO -> lưới ban đầu (thay template + căn thô) -> ghép / fit / dịch ±1 / snap với YOLO
    như tự động. Chỉ dùng khi is_hybrid_counts(n12, n13)."""
    H, cols, rows = anchor_homography(anchor_boxes, n12, n13)
    k = len(np.asarray(anchor_boxes).reshape(-1, 4))
    snapped = snap_anchors(anchor_boxes, boxes, anchor_grid_pitch(H, cols, rows, k))
    H0, _, _ = anchor_homography(snapped, n12, n13)
    _, wh = anchor_centers_wh(anchor_boxes)
    return complete_grid(boxes, img_w, img_h, template, H0=H0, box_wh=wh)


def well_names(result, img_w, img_h):
    """Tên A1..P24 cho từng nút — CHỈ hợp lệ khi plate nằm ngang đúng chiều như ảnh gốc
    (A1 trái-trên). Dùng cho gán nhãn / eval, không dùng trong app."""
    if img_h > img_w:
        raise ValueError("canvas doc: khong xac dinh duoc A1 (chi dung cho anh goc nam ngang)")
    return [C.well_name(i) for i in range(C.N_WELLS)]
