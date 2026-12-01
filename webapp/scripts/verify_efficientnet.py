"""So dự đoán của backend với dự đoán test đã lưu trên Kaggle (bước 8 B7-G16-ATTN, nhánh cục bộ và nhánh toàn cục 6b).

Cần:
  - weights/efficientnet/b7_agcnn_grid16_attn/{pred_test_val_auc.npy (hoặc pred_test.npy), test_index.csv}
  - (tuỳ chọn) weights/efficientnet/b7_local_grid16_attn/pred_test_val_auc.npy  (nhánh cục bộ MIL, cùng thứ tự test_index.csv)
  - (tuỳ chọn) weights/efficientnet/focal_msa/pred_test.npy                      (nhánh toàn cục 6b, cùng thứ tự)
  - một thư mục chứa vài ảnh test NIH bản 224x224 (bộ khanfashee/nih-chest-x-ray-14-224x224-resized),
    tên file đúng như cột "Image Index" (vd 00000003_000.png)

Chạy (trong thư mục webapp/):
  .venv\\Scripts\\python -m scripts.verify_efficientnet --images D:\\duong\\dan\\anh_test_224 --n 20

Notebook chạy backbone bằng mixed_float16 (GPU), backend chạy float32 (CPU) nên lệch cỡ 1e-3 là bình thường.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import LABELS  # noqa: E402
from backend.models.efficientnet_agcnn import EfficientNetAGCNN  # noqa: E402


def _first(*paths):
    return next((p for p in paths if p.is_file()), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="thư mục ảnh test NIH 224x224")
    ap.add_argument("--n", type=int, default=20, help="số ảnh tối đa để so")
    ap.add_argument("--tol", type=float, default=1e-2)
    args = ap.parse_args()

    m = EfficientNetAGCNN()
    m.load_safely()
    if m.status != "ready":
        sys.exit(f"Mô hình chưa sẵn sàng: {m.status_message()}")

    fdir = m.dir / "b7_agcnn_grid16_attn"
    f_fused = _first(fdir / "pred_test_val_auc.npy", fdir / "pred_test.npy")
    if f_fused is None or not (fdir / "test_index.csv").is_file():
        sys.exit(f"Thiếu pred_test_val_auc.npy / test_index.csv trong {fdir}")
    with open(fdir / "test_index.csv", encoding="utf-8") as fh:
        names = [r["Image Index"] for r in csv.DictReader(fh)]
    refs = {"B8 gộp": ("p_fused", np.load(f_fused))}
    f_loc = _first(m.dir / "b7_local_grid16_attn" / "pred_test_val_auc.npy")
    if f_loc is not None:
        refs["cục bộ MIL"] = ("p_local", np.load(f_loc))
    f_6b = _first(m.dir / "focal_msa" / "pred_test.npy")
    if f_6b is not None:
        refs["toàn cục 6b"] = ("p_global_6b", np.load(f_6b))
    for tag, (_, ref) in refs.items():
        assert ref.shape == (len(names), len(LABELS)), (tag, ref.shape)

    img_dir = Path(args.images)
    available = {p.name: p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    rows = [(i, n) for i, n in enumerate(names) if n in available][: args.n]
    if not rows:
        sys.exit(f"Không có ảnh nào trong {img_dir} trùng tên với test_index.csv")

    worst = {tag: 0.0 for tag in refs}
    for i, name in rows:
        m.predict(available[name].read_bytes())
        d = m.last_debug
        parts = []
        for tag, (key, ref) in refs.items():
            dv = float(np.abs(d[key] - ref[i]).max())
            worst[tag] = max(worst[tag], dv)
            parts.append(f"lệch {tag} {dv:.2e}")
        print(f"{name}: " + " | ".join(parts))
    print(f"\n{len(rows)} ảnh | lệch lớn nhất: " + ", ".join(f"{t} = {v:.2e}" for t, v in worst.items()))
    ok = all(v < args.tol for v in worst.values())
    print("KHỚP" if ok else f"KHÔNG KHỚP (ngưỡng {args.tol}) — kiểm tra lại file trọng số / ảnh đầu vào")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
