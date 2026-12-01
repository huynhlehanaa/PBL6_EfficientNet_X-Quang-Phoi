"""Danh sách mô hình của hệ thống.

Bổ sung ResNet / DenseNet sau này:
  1. Viết models/resnet_xxx.py với lớp kế thừa BaseChestModel (xem efficientnet_agcnn.py làm mẫu):
     required_files(), load(), _predict(bytes) -> dict cùng định dạng với EfficientNetAGCNN._predict.
  2. Thay dòng PlannedModel tương ứng dưới đây bằng lớp mới.
Frontend đọc GET /api/models nên không phải sửa giao diện.
"""
import threading

from .base import BaseChestModel, PlannedModel
from .efficientnet_agcnn import EfficientNetAGCNN

MODELS: dict[str, BaseChestModel] = {
    "efficientnet": EfficientNetAGCNN(),
    "resnet": PlannedModel("resnet", "ResNet", "ResNet — đang huấn luyện, sẽ bổ sung sau."),
    "densenet": PlannedModel("densenet", "DenseNet", "DenseNet — đang huấn luyện, sẽ bổ sung sau."),
}


def load_all_in_background() -> threading.Thread:
    def _run():
        for m in MODELS.values():
            m.load_safely()

    t = threading.Thread(target=_run, name="model-loader", daemon=True)
    t.start()
    return t
