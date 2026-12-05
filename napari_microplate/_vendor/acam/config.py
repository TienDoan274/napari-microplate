"""Hằng số dùng chung cho TOÀN BỘ pipeline.

Đây là nguồn sự thật duy nhất: build dữ liệu, train, eval và app mobile (bước 40 export
các giá trị này ra `pipeline_config.json` cho app) đều đọc từ đây. Sửa một giá trị ở đây
là sửa cho mọi stage — không định nghĩa lại hằng số trong script.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ─────────────────────────────────────────────
# Đường dẫn
# ─────────────────────────────────────────────
RAW_DIR = ROOT / "ori_data" / "data"                    # dữ liệu gốc, CHỈ ĐỌC
RAW_BATCHES = ("Data_20220425", "Data_20221011")        # mỗi batch: <plate>/{wellcoors.txt, Detection/, Patches/}
INFO_CSV = RAW_DIR / "Data_20220425_WellClasses" / "info.csv"
CORNER_LABEL_DIR = ROOT / "ori_data" / "annotations" / "plate_corners"   # 4 góc plate (anno thêm), <plate>.txt

DATA_DIR = ROOT / "data"                                # dữ liệu sinh ra (gitignored)
MANIFEST_DIR = DATA_DIR / "manifest"
PLATES_JSON = MANIFEST_DIR / "plates.json"
GRID_TEMPLATE_JSON = MANIFEST_DIR / "grid_template.json"
SPLITS_JSON = ROOT / "configs" / "splits.json"          # split theo plate, dùng chung cho mọi stage (tracked)

OUTPUTS_DIR = ROOT / "outputs"                          # report, ảnh visualize (gitignored)
WEIGHTS_DIR = ROOT / "weights"
APP_V1_WEIGHTS = WEIGHTS_DIR / "app_v1"                 # weights app đang dùng trước khi tái cấu trúc

# Tên file ONNX trong 1 thư mục weights (giống tên asset trong app)
ONNX_STAGE1 = "stage1_corners.onnx"
ONNX_STAGE2 = "stage2_wells.onnx"
ONNX_STAGE3 = "stage3_classifier.onnx"

# ─────────────────────────────────────────────
# Plate 384 well: hàng A..P (dọc), cột 1..24 (ngang); A1 ở góc trái-trên ảnh gốc
# ─────────────────────────────────────────────
ROWS, COLS = 16, 24
ROW_LETTERS = "ABCDEFGHIJKLMNOP"
N_WELLS = ROWS * COLS


def well_name(idx):
    """Chỉ số well theo thứ tự hàng (0..383) -> tên 'A1'..'P24'."""
    return f"{ROW_LETTERS[idx // COLS]}{idx % COLS + 1}"


def well_index(row_letter, col):
    """('A', 1) -> 0 ... ('P', 24) -> 383."""
    return ROW_LETTERS.index(row_letter) * COLS + (int(col) - 1)


# ─────────────────────────────────────────────
# Class well
# ─────────────────────────────────────────────
CLASS_NAMES = ["Growth", "NoGrowth", "NoAgar"]
CLASS_IDS = {n: i for i, n in enumerate(CLASS_NAMES)}
GROWTH = 0
UNKNOWN = -1       # chưa biết class -> không dùng cho Stage 3: well của plate không có trong info.csv,
                   # hoặc ô trống nhưng trông vàng nhạt (xem EMPTY_WELL_MIN_HUE)
# info.csv chỉ liệt kê một phần well. Ô TRỐNG của plate có gán nhãn:
#   - màu xanh lam/cyan (Hue ~52..84) -> Growth (xác nhận từ thầy hướng dẫn), đánh dấu `implicit`
#     (nhãn suy ra, không phải từ info.csv) để lấy mẫu con khi build Stage 3 và báo cáo riêng;
#   - màu vàng nhạt (Hue < ngưỡng, giống Growth/NoGrowth/NoAgar có nhãn ~19..32) -> nhiều khả năng là
#     well chưa được gán nhãn (vd. cột đối chứng 1-2, 23-24 của một số plate) -> UNKNOWN.
# Hue = trung bình vùng giữa ảnh Patches/, thang OpenCV 0..180.
EMPTY_WELL_MIN_HUE = 45
CLASS_COLORS_BGR = {
    0: (0, 170, 0),       # Growth   - xanh lá
    1: (0, 0, 220),       # NoGrowth - đỏ
    2: (200, 0, 200),     # NoAgar   - tím
}

# ─────────────────────────────────────────────
# Stage 1 — căn plate (EfficientNet-B3 hồi quy 4 góc plate)
# ─────────────────────────────────────────────
PLATE_MARGIN = 0.08          # canvas warp nới thêm 8% mỗi phía quanh plate
STAGE1_IMG_SIZE = 896
STAGE1_MEAN, STAGE1_STD = 0.485, 0.229
# Stage 1 bản 3 kênh (thí nghiệm ảnh màu): RGB, chuẩn hoá ImageNet từng kênh
STAGE1_MEAN_RGB, STAGE1_STD_RGB = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Ảnh đầu vào từ mọi nguồn (máy ảnh 40+ MP, điện thoại, ảnh chụp màn hình, camera kém) — bước 44 đo độ bền
MAX_IMAGE_SIDE = 4800        # cạnh dài > 4800 px -> thu về 4800 (INTER_AREA) ngay sau khi đọc ảnh = "ảnh làm việc": mọi toạ
                             # độ pipeline (góc, warp) theo ảnh này. Ảnh train 4256 px; ảnh 8000 px không chính xác hơn
                             # mà tốn RAM / chậm trên điện thoại
STAGE1_CANVAS_ASPECT = 1.5   # Stage 1 chỉ train trên khung 3:2 NGANG (4256x2832) rồi resize 896x896 không giữ tỉ lệ:
STAGE1_ASPECT_TOL = 0.03     #   ảnh dọc -> xoay 90° cùng chiều kim đồng hồ; tỉ lệ khung lệch > 3% so với 3:2 -> thêm nền
STAGE1_PAD_BORDER_FRAC = 0.02  # màu nền = trung vị (dưới) các pixel gray trong viền rộng 2% cạnh ngắn của ảnh
                             # (bước 44: ảnh dọc 92/132 ảnh đủ ô, khung vuông 126/132 khi không chuẩn hoá)

# ─────────────────────────────────────────────
# Stage 2 — detect well (YOLOv8n 1 kênh) + hoàn thiện lưới 384
# ─────────────────────────────────────────────
STAGE2_IMG_SIZE = 640
STAGE2_PAD_VALUE = 114       # giống letterbox của Ultralytics lúc train
# Ảnh tối / tương phản thấp làm YOLO sót well nhạt (lưới vẫn đúng nhờ nội suy, nhưng box kém chính xác hơn). Khi lưới
# phải nội suy > STAGE2_RETRY_INTERP_FRAC số ô: chạy lại YOLO trên ảnh warp đã kéo giãn tương phản (percentile
# STAGE2_RETRY_STRETCH %, acam.inference.contrast_stretch) và giữ kết quả khớp được nhiều ô hơn. Ảnh bình thường
# không đổi gì. Không bật kéo giãn cho mọi ảnh: trên ảnh thường nó sinh thêm ~8 box thừa / ảnh (22_eval_stage2 --stretch).
STAGE2_RETRY_INTERP_FRAC = 0.05
STAGE2_RETRY_STRETCH = (1.0, 99.0)
STAGE2_CONF = 0.05
STAGE2_IOU = 0.15            # NMS: loại box có IoU > ngưỡng này
STAGE2_MAX_DET = 500         # lấy dư rồi để complete_grid loại FP (không cắt ở 384)
GRID_GATES = (0.5, 0.4, 0.35)   # ngưỡng ghép detection <-> nút lưới, theo bội số pitch, qua từng vòng lặp
GRID_SNAP_TOL = 0.2          # box YOLO lệch nút lưới đã fit > 0.2 pitch -> dùng vị trí nút lưới (box lệch/đè 2 well)
GRID_MAX_REFINE = 8          # sau các gate: lặp fit homography tiếp (gate cuối) tới khi số cặp ghép không tăng
                             # (cần khi góc Stage 1 lệch nhiều -> lưới ban đầu méo phối cảnh, vd. plate nhỏ + xoay mạnh)
GRID_PHASE_RADIUS = 4        # căn pha lưới chỉ bằng detection trong bán kính 4 ô quanh tâm lưới: góc Stage 1 lệch làm plate
                             # warp bị xiên / méo phối cảnh -> pha lệch dần ra mép; ở tâm template sai ít nhất
GRID_GROW_RADII = (2, 4, 6, 9, 12)   # ghép lan từ tâm: fit trên các nút lưới trong bán kính tăng dần (ô) trước khi ghép cả lưới
GRID_GROW_HOMOGRAPHY = 6     # từ bán kính này fit homography (nhỏ hơn: affine)
COARSE_MIN_CONF = 0.25       # căn pha lưới chỉ dùng detection conf >= ngưỡng này (khi có đủ 50 box như vậy)
COARSE_SCALE_CLIP = (0.8, 1.25)   # giới hạn hệ số co giãn lưới ở bước căn thô
GT_MATCH_PITCH = 0.35        # eval: nút lưới cách GT < 0.35 pitch thì coi là đúng

# Dữ liệu Stage 2 (bước 20) = đúng tensor YOLO nhận lúc inference: ảnh chụp -> góc Stage 1 -> warp -> letterbox
STAGE2_DATA_VIEWS = 8                    # mỗi mẫu base: 1 ảnh gốc + 7 ảnh "chụp" zoom-out / lệch tâm / xoay ±180°
STAGE2_DATA_ZOOM = (0.35, 0.9)           # zoom-out (x scale an toàn) — rộng hơn Stage 1 để có plate nhỏ trong khung
STAGE2_DATA_GT_CORNER_P = 0.4            # tỉ lệ ảnh warp bằng góc GT + jitter (góc chỉnh tay / Stage 1 khác); còn lại góc Stage 1
STAGE2_DATA_JITTER = (0.01, 0.03)       # góc GT + jitter: σ, kẹp — theo kích thước plate trên ảnh (~ sai số Stage 1 đo được)
STAGE2_DATA_S1_FAIL_FRAC = 0.04          # góc Stage 1 lệch > 4% đường chéo plate = hỏng (user sẽ chỉnh tay) -> dùng góc GT + jitter
STAGE2_DATA_JPEG_P, STAGE2_DATA_JPEG_Q = 0.5, (60, 92)   # nén JPEG ảnh chụp như ảnh điện thoại
STAGE2_DATA_MIN_VISIBLE = 0.5            # well bị cắt ở mép canvas: giữ nhãn nếu còn >= 50% diện tích box

# ─────────────────────────────────────────────
# Kiểm tra chất lượng kết quả tự động (app hiện cảnh báo "nên kiểm tra / chỉnh tay"; không chặn pipeline)
# Ngưỡng chọn bằng pipelines/43_eval_manual_fallback.py: 198 ảnh test (gốc + zoom-out/xoay mạnh), đều đúng
# 384/384, có aspect 1.43..1.64, góc 85.7..95.5°, diện tích 4.3%..61% ảnh -> không ảnh nào bị báo sai.
# ─────────────────────────────────────────────
QC_S1_ASPECT_RANGE = (1.2, 1.85)     # cạnh dài / cạnh ngắn của tứ giác 4 góc (plate chuẩn 127.8/85.5 ≈ 1.50)
QC_S1_MIN_AREA_FRAC = 0.02           # diện tích tứ giác / diện tích ảnh (plate chụp xa nhất trong test: 4.3%)
QC_S1_ANGLE_RANGE_DEG = (70, 110)    # mọi góc trong của tứ giác phải nằm trong khoảng này (và tứ giác phải lồi)
QC_S2_MAX_INTERP_FRAC = 0.20         # > 20% ô phải nội suy (YOLO không thấy) -> cảnh báo
                                     # (test: tối đa 57/384 = 15% ở ảnh tối/mờ mà lưới vẫn đúng 384/384)
QC_S2_MIN_PITCH_PX = 26            # bước lưới trên plate warp < 26 px (plate ~680 px ngang trên ảnh) -> "ảnh độ phân giải thấp".
                                     # Thu nhỏ ảnh test: pitch >= 26 px macro-F1 0.93-0.94; 23-26 px 0.92 (R NoAgar 0.80);
                                     # 17-20 px 0.85 (R NoAgar 0.54); lưới vẫn đủ 384 ô ở mọi mức. Ảnh test thường: pitch >= 35
QC_S2_MAX_SNAP_FRAC = 0.05           # > 5% box YOLO lệch lưới (bị snap) -> cảnh báo (test: tối đa 8/384)

# ─────────────────────────────────────────────
# Chế độ thủ công trên app: Stage 2 từ 3 box ① đầu-trái, ② đầu-phải (cùng hàng), ③ cuối-trái (cùng cột)
# ─────────────────────────────────────────────
MANUAL_MAX_PER_AXIS = 64             # số well tối đa mỗi chiều khi nhập tay
MANUAL_PITCH_RATIO_RANGE = (0.8, 1.25)   # pitch 2 chiều suy ra từ 3 box phải gần nhau, lệch hơn -> "số hàng/cột bị đảo?"

# ─────────────────────────────────────────────
# Stage 3 — phân loại well
# ─────────────────────────────────────────────
STAGE3_CROP_SIZE = 64
WELL_MARGIN_RATIO = 0.05     # crop well = bbox nới 5% mỗi phía
# Augment "ảnh độ phân giải thấp / camera kém" khi train CNN (online, acam.augment.pixel.low_res_crop): mô phỏng
# đúng inference trên ảnh có plate nhỏ — well chỉ còn s x s px trên ảnh (s ~ 0.85 pitch), crop rồi phóng lên 64
# (INTER_AREA). Với xác suất p: thu crop về s (log-uniform trong khoảng), blur σ (px ảnh nhỏ), JPEG (p, q), phóng
# lại 64. Eval 44: plate đường chéo < 500 px (s < ~15) macro-F1 0.57 khi chưa có augment này.
# MẶC ĐỊNH TẮT (= model đang deploy, weights/stage3). Ứng viên p=0.25 (weights/stage3_v2_degrade), bước 44 cả 2 có
# chuẩn hoá độ sáng theo plate: poor_1024 0.676 vs 0.496, res_640 0.653 vs 0.589, res_1024 0.893 vs 0.858, nhưng
# dark 0.905 vs 0.925, cast 0.917 vs 0.924, native 0.929 vs 0.930 -> đánh đổi, chờ quyết định.
STAGE3_DEGRADE_P = 0.0
STAGE3_DEGRADE_SIZE = (12, 48)
STAGE3_DEGRADE_BLUR = (0.0, 1.5)
STAGE3_DEGRADE_JPEG_P = 0.5
STAGE3_DEGRADE_JPEG_Q = (30, 90)
# Augment QUANG HỌC khi train CNN (online, acam.augment.pixel.photometric_crops): áp trên crop BGR TRƯỚC khi đổi
# xám -> ứng viên màu và xám chịu cùng biến đổi. Với xác suất p: tương phản quanh mức trung bình crop × U(CONTRAST),
# độ sáng × U(GAIN), từng kênh B,G,R × U(WB) (cân bằng trắng của camera khác). Ảnh tối 27193 (project "new"):
# crop well ×0.58 độ sáng so với test, màu gần trung tính -> GAIN phủ tới 0.4.
# MẶC ĐỊNH TẮT: CV bước 31 (macro-F1 tuned, sạch / degraded / dark / cast):
#   gray + degrade 0.902 / 0.839 / 0.640 / 0.888;  gray + degrade + photo 0.3: 0.886 / 0.817 / 0.868 / 0.878
#   rgb + degrade  0.880 / 0.792 / 0.569 / 0.539;  rgb + degrade + photo 0.3:  0.853 / 0.790 / 0.828 / 0.784
# -> ảnh tối xử lý bằng chuẩn hoá độ sáng theo plate lúc inference (STAGE3_PLATE_*), không mất độ chính xác ảnh thường;
#    ảnh màu kém hơn xám và rất nhạy cân bằng trắng camera -> Stage 3 giữ xám.
STAGE3_PHOTO_P = 0.0
STAGE3_PHOTO_GAIN = (0.4, 1.0)
STAGE3_PHOTO_CONTRAST = (0.6, 1.0)
STAGE3_PHOTO_WB = (0.85, 1.15)
# Chuẩn hoá độ sáng THEO PLATE trước Stage 3 (inference + app, acam.models.stage3.plate_gain): trung vị độ sáng gray
# các crop của plate < REF (ảnh tối) -> nhân mọi crop với gain = REF / trung vị, kẹp [1, GAIN_MAX]. REF = p5 trung vị
# plate trong dev (train+val, gồm cả bản augment tối b01-b10); ảnh gốc 199-216 -> không bao giờ chạm. Eval 32 trên
# crop test, model đang deploy: dark 0.817 -> 0.923, sáng x0.45 0.659 -> 0.923, crop thường không đổi (0.9215).
# Augment quang học khi train (STAGE3_PHOTO_*) chỉ đạt dark 0.868 nhưng mất 0.013 macro-F1 crop thường (CV).
STAGE3_PLATE_REF_GRAY = 141.0
STAGE3_PLATE_GAIN_MAX = 2.5
# CNN: graph ONNX lấy trung bình softmax của crop ở 4 hướng xoay 90° (acam.export._SoftmaxTTA) -> kết quả gần như
# không phụ thuộc hướng plate. Bước 31 ghi vào stage3_meta.json ("tta_rot4"); bước 40 và Stage3Bundle đọc từ meta.
STAGE3_TTA_ROT4 = True
# Biến thể eval tất định (bước 31 trên crop out-of-fold, 32 trên crop test, 44 trên ảnh nguyên tấm)
EVAL_DARK = (0.55, 0.85)                                # (gain, contrast): như 27193
EVAL_CAST_WB = ((1.15, 1.0, 0.85), (0.85, 1.0, 1.15))   # hệ số B,G,R: lệch cân bằng trắng ±15% (lạnh / ấm)

SEED = 42
