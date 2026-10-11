"""acam — thư viện dùng chung cho pipeline phân tích microplate 384 well.

Các bước chạy nằm ở `pipelines/` (đánh số theo thứ tự). Mọi hằng số ở `acam.config`.
"""
import os

# Ảnh *_DET.tif có tag lạ -> OpenCV in cảnh báo mỗi lần đọc; chỉ giữ log mức ERROR (tiến trình con kế thừa).
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
try:
    import cv2
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:  # noqa: BLE001
    pass
