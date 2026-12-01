"""Cấu hình chung của backend PneumoAI."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
WEBAPP_DIR = BACKEND_DIR.parent
FRONTEND_DIR = WEBAPP_DIR / "frontend"
WEIGHTS_DIR = Path(os.environ.get("PNEUMOAI_WEIGHTS_DIR", BACKEND_DIR / "weights"))

# 14 nhãn NIH ChestX-ray14 theo ĐÚNG thứ tự đầu ra của mô hình
# (notebook: np.unique(...) -> thứ tự alphabet, bỏ 'No Finding').
LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
    "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]

LABELS_VI = {
    "Atelectasis": "Xẹp phổi",
    "Cardiomegaly": "Bóng tim to",
    "Consolidation": "Đông đặc phổi",
    "Edema": "Phù phổi",
    "Effusion": "Tràn dịch màng phổi",
    "Emphysema": "Khí phế thũng",
    "Fibrosis": "Xơ phổi",
    "Hernia": "Thoát vị hoành",
    "Infiltration": "Thâm nhiễm phổi",
    "Mass": "Khối u phổi",
    "Nodule": "Nốt mờ phổi",
    "Pleural_Thickening": "Dày màng phổi",
    "Pneumonia": "Viêm phổi",
    "Pneumothorax": "Tràn khí màng phổi",
}

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
TOP_K_HEATMAPS = 5                   # số bệnh (xác suất cao nhất) được trả heat map
