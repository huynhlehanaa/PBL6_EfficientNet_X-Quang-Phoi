"""Giao diện chung cho mọi mô hình phân loại X-quang ngực.

Muốn thêm ResNet / DenseNet: viết một lớp kế thừa BaseChestModel (cài load() và _predict()),
rồi thay PlannedModel tương ứng trong registry.py. Frontend tự nhận qua GET /api/models.
"""
from __future__ import annotations

import sys
import threading
import traceback


def log(msg: str) -> None:
    """print an toàn với console Windows (cp1252 không in được tiếng Việt)."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(msg.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)


class ModelStatus:
    LOADING = "loading"
    READY = "ready"
    MISSING_WEIGHTS = "missing_weights"
    ERROR = "error"
    COMING_SOON = "coming_soon"


class ModelNotAvailable(Exception):
    """Mô hình chưa thể dự đoán (chưa có, đang nạp, thiếu trọng số, lỗi nạp)."""

    def __init__(self, status: str, message: str, missing_files: list[str] | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.missing_files = missing_files or []


class InvalidImage(Exception):
    pass


class BaseChestModel:
    key: str = ""
    display_name: str = ""
    description: str = ""
    auc_macro: float | None = None   # AUC-ROC macro trên tập test (để hiển thị)

    def __init__(self):
        self.status = ModelStatus.LOADING
        self.error_message = ""
        self.missing_files: list[str] = []
        self._lock = threading.Lock()

    # ---- vòng đời -------------------------------------------------------
    def required_files(self) -> list:
        """Danh sách Path bắt buộc phải có trước khi nạp."""
        return []

    def load(self) -> None:
        raise NotImplementedError

    def load_safely(self) -> None:
        """Gọi trong luồng nền lúc khởi động: không bao giờ ném lỗi ra ngoài."""
        missing = [str(p) for p in self.required_files() if not p.is_file()]
        if missing:
            self.status = ModelStatus.MISSING_WEIGHTS
            self.missing_files = missing
            self.error_message = "Thiếu file trọng số: " + ", ".join(missing)
            log(f"[{self.key}] {self.error_message}")
            return
        try:
            self.status = ModelStatus.LOADING
            self.load()
            self.status = ModelStatus.READY
            log(f"[{self.key}] sẵn sàng")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.status = ModelStatus.ERROR
            self.error_message = f"Lỗi nạp mô hình: {exc}"

    # ---- suy luận -------------------------------------------------------
    def predict(self, image_bytes: bytes) -> dict:
        if self.status != ModelStatus.READY:
            raise ModelNotAvailable(self.status, self.status_message(), self.missing_files)
        with self._lock:
            return self._predict(image_bytes)

    def _predict(self, image_bytes: bytes) -> dict:
        raise NotImplementedError

    # ---- mô tả ----------------------------------------------------------
    def status_message(self) -> str:
        return {
            ModelStatus.LOADING: f"Mô hình {self.display_name} đang được nạp, vui lòng thử lại sau ít giây.",
            ModelStatus.READY: f"Mô hình {self.display_name} sẵn sàng.",
            ModelStatus.COMING_SOON: f"Mô hình {self.display_name} đang được phát triển và sẽ được bổ sung sau.",
        }.get(self.status, self.error_message or f"Mô hình {self.display_name} chưa sẵn sàng.")

    def info(self) -> dict:
        return {
            "key": self.key,
            "name": self.display_name,
            "status": self.status,
            "message": self.status_message(),
            "description": self.description,
            "auc_macro": self.auc_macro,
            "missing_files": self.missing_files,
        }


class PlannedModel(BaseChestModel):
    """Chỗ giữ cho mô hình chưa huấn luyện xong (ResNet, DenseNet)."""

    def __init__(self, key: str, display_name: str, description: str = ""):
        super().__init__()
        self.key, self.display_name, self.description = key, display_name, description
        self.status = ModelStatus.COMING_SOON

    def load_safely(self) -> None:
        self.status = ModelStatus.COMING_SOON

    def predict(self, image_bytes: bytes) -> dict:
        raise ModelNotAvailable(ModelStatus.COMING_SOON, self.status_message())
