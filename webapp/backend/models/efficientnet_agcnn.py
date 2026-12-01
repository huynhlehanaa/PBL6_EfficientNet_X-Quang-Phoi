"""EfficientNet-B0 bước 8 (B7-G16-ATTN): Aug + ES + Focal + MSA + AG-CNN, nhánh cục bộ MIL trên lưới 4x4, gộp attention.

Tái tạo đúng pipeline của 3 notebook bước 8 (`8-efficientnetb0-aug-es-focal-msa-agcnn-16-mil{1,2-4,3}`):
  phần 1 (cell 17)          : lưới CỐ ĐỊNH 4x4 = 16 vùng vuông 90 px (40% cạnh ảnh 224), chồng 1/2, phóng lên 224 (không dùng CAM)
  phần 2 (cell 19-20)       : nhánh cục bộ B0 + MSA trên từng vùng; attention riêng từng bệnh (Ilse et al., 2018)
                              a_jc = softmax_j( wa_c . tanh(V l_j + bV) )
  phần 3 (cell 23, 27, 45)  : nhánh gộp z_c = W_F,g[:, c] . g + sum_j a_jc (W_F,l[:, c] . l_j) + b_c -> sigmoid; heat map
Kết quả trên tập test NIH (chia theo bệnh nhân): AUC-ROC macro 0.8310 (val 0.8570).
"""
from __future__ import annotations

import base64
import csv
import json
import os
import time

import cv2
import numpy as np

from ..config import LABELS, LABELS_VI, TOP_K_HEATMAPS, WEIGHTS_DIR
from .base import BaseChestModel, InvalidImage, log

S = 224                      # kích thước ảnh vào của cả hai nhánh
D_FEAT = 1408                # 1280 (top_activation) + 2 x 64 (MSA)

# ---- lưới vùng cố định (phần 1, bộ grid16) ----
GRID_N = 4
GRID_FRAC = 2.0 / (GRID_N + 1)          # 0.4 -> vùng 90 px trên ảnh 224
K_CROPS = GRID_N * GRID_N               # 16
LOCAL_SIZE = 224
TOP_K_REGIONS = 3                       # số bệnh nghi nhất được trả về "vùng quyết định" để vẽ lên ảnh

# ---- ô ngoại lai của feature map msa_concat (tính trên 512 ảnh validation trong notebook phần 3; chỉ dùng cho heat map) ----
OUTLIER_CELLS_GLOBAL = [(0, 6), (1, 5)]
OUTLIER_CELLS_LOCAL = [(5, 5), (6, 6)]

# ---- giá trị dự phòng (output notebook phần 3, cell 33 và 41) khi thiếu thresholds.csv / result.json ----
FALLBACK_THRESHOLDS = {
    "Atelectasis": 0.3736, "Cardiomegaly": 0.3185, "Consolidation": 0.3477, "Edema": 0.3621,
    "Effusion": 0.4231, "Emphysema": 0.3779, "Fibrosis": 0.3084, "Hernia": 0.3080,
    "Infiltration": 0.3653, "Mass": 0.3934, "Nodule": 0.3755, "Pleural_Thickening": 0.3078,
    "Pneumonia": 0.2206, "Pneumothorax": 0.3497,
}
FALLBACK_HEAT_WEIGHT_LOCAL = {
    "Atelectasis": 0.5261, "Cardiomegaly": 0.5456, "Consolidation": 0.5079, "Edema": 0.4959,
    "Effusion": 0.5167, "Emphysema": 0.4918, "Fibrosis": 0.5257, "Hernia": 0.5392,
    "Infiltration": 0.5174, "Mass": 0.5528, "Nodule": 0.5921, "Pleural_Thickening": 0.5183,
    "Pneumonia": 0.5030, "Pneumothorax": 0.4943,
}
FALLBACK_AUC_MACRO = 0.8310


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# =====================================================================================================
# Hàm của notebook (chép nguyên logic)
# =====================================================================================================
def clean_cells(F, cells):
    """Thay mỗi ô ngoại lai bằng trung bình các ô kề (8 hướng) không ngoại lai. F: (N, H, W, C)."""
    if not cells:
        return F
    F = np.asarray(F, "float32")
    G = F.copy()
    H_, W_ = F.shape[1:3]
    for r, c in cells:
        nb = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
              if (dr or dc) and 0 <= r + dr < H_ and 0 <= c + dc < W_ and (r + dr, c + dc) not in cells]
        if not nb:
            nb = [(a, b) for a in range(H_) for b in range(W_) if (a, b) not in cells]
        if nb:
            G[:, r, c, :] = np.mean([F[:, a, b, :] for a, b in nb], axis=0)
    return G


def grid_boxes(H0, W0):
    """16 khung vuông (x0, y0, side) theo hàng (trên -> dưới), trong hàng trái -> phải (phần 1, cell 17)."""
    side = int(round(GRID_FRAC * min(H0, W0)))
    xs = np.linspace(0, W0 - side, GRID_N).round().astype(int)
    ys = np.linspace(0, H0 - side, GRID_N).round().astype(int)
    return [(int(x0), int(y0), side) for y0 in ys for x0 in xs]


def cut_and_resize(img, x0, y0, side):
    return cv2.resize(img[y0:y0 + side, x0:x0 + side], (LOCAL_SIZE, LOCAL_SIZE), interpolation=cv2.INTER_LINEAR)


def attention(L, W):
    """Trọng số attention (K, 14) của phần 2 từ đặc trưng cục bộ L (K, 1408); softmax theo vùng."""
    h = np.tanh(L @ W["V"] + W["bV"])
    if "U" in W:                                                   # gated attention (không dùng ở bản đã train, giữ cho đủ)
        h = h * _sigmoid(L @ W["U"] + W["bU"])
    s = h @ W["wa"]
    s = s - s.max(axis=0, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=0, keepdims=True)


# =====================================================================================================
# Tiền xử lý ảnh tải lên
# =====================================================================================================
def decode_to_gray224(image_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """Bytes ảnh -> ảnh xám uint8 224x224 (như bộ NIH 224 dùng khi huấn luyện) + kích thước gốc (H, W)."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise InvalidImage("Không đọc được tệp ảnh (chỉ hỗ trợ PNG, JPG, JPEG).")
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:                         # ảnh 16 bit -> 8 bit theo min-max
        img = img.astype("float32")
        img = (255.0 * (img - img.min()) / max(float(img.max() - img.min()), 1e-6)).round().astype(np.uint8)
    h0, w0 = img.shape[:2]
    if min(h0, w0) < 32:
        raise InvalidImage("Ảnh quá nhỏ để phân tích.")
    if (h0, w0) != (S, S):
        interp = cv2.INTER_AREA if min(h0, w0) > S else cv2.INTER_LINEAR
        img = cv2.resize(img, (S, S), interpolation=interp)
    return img, (h0, w0)


def _to_rgb_batch(gray_list):
    """Danh sách ảnh xám uint8 -> batch float32 (N, 224, 224, 3) thang 0-255 (RESCALE_255 = False)."""
    x = np.stack(gray_list).astype("float32")
    return np.repeat(x[..., None], 3, axis=-1)


def _heat_png_data_url(heat: np.ndarray) -> str:
    """Heat map [0, 1] 224x224 -> PNG RGBA (bảng màu JET, độ trong suốt theo heat) dạng data URL."""
    h = np.clip(heat / max(float(heat.max()), 1e-6), 0.0, 1.0)
    color = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)          # BGR
    alpha = np.clip((h - 0.15) / 0.85, 0.0, 1.0) * 215.0
    rgba = np.dstack([color, alpha.astype(np.uint8)])                                 # BGRA cho cv2.imencode
    ok, png = cv2.imencode(".png", rgba)
    assert ok
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")


# =====================================================================================================
# Mô hình
# =====================================================================================================
class EfficientNetAGCNN(BaseChestModel):
    key = "efficientnet"
    display_name = "EfficientNet"
    description = ("EfficientNet-B0 bước 8 (B7-G16-ATTN): Aug + ES + Focal + lớp dense MSA + AG-CNN hai nhánh; "
                   "nhánh cục bộ MIL trên lưới 4x4 (16 vùng) gộp bằng attention riêng từng bệnh, "
                   "ngưỡng F1 từng bệnh chọn trên validation.")
    auc_macro = FALLBACK_AUC_MACRO

    def __init__(self, weights_dir=None):
        super().__init__()
        self.dir = (weights_dir or WEIGHTS_DIR / "efficientnet")
        self.f_global = self.dir / "focal_msa" / "weights_val_auc.h5"
        self.f_local = self.dir / "b7_local_grid16_attn" / "weights_val_auc.h5"
        self.f_fusion = self.dir / "b7_agcnn_grid16_attn" / "weights_val_auc.h5"
        self.f_thresholds = self.dir / "b7_agcnn_grid16_attn" / "thresholds.csv"
        self.f_result = self.dir / "b7_agcnn_grid16_attn" / "result.json"
        self.thresholds = np.array([FALLBACK_THRESHOLDS[l] for l in LABELS], "float32")
        self.hw_l = np.array([FALLBACK_HEAT_WEIGHT_LOCAL[l] for l in LABELS], "float32")
        self.boxes = grid_boxes(S, S)

    def required_files(self):
        return [self.f_global, self.f_local, self.f_fusion]

    # ------------------------------------------------------------------
    def _load_metadata(self):
        if self.f_thresholds.is_file():
            with open(self.f_thresholds, encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            thr = {r[0]: float(r[1]) for r in rows[1:] if len(r) >= 2}
            missing = [l for l in LABELS if l not in thr]
            if missing:
                log(f"[{self.key}] thresholds.csv thiếu {missing} -> dùng giá trị dự phòng cho các bệnh này")
            self.thresholds = np.array([thr.get(l, FALLBACK_THRESHOLDS[l]) for l in LABELS], "float32")
        else:
            log(f"[{self.key}] Không thấy {self.f_thresholds} -> dùng ngưỡng dự phòng từ notebook")
        if self.f_result.is_file():
            with open(self.f_result, encoding="utf-8") as fh:
                res = json.load(fh)
            if res.get("labels") and list(res["labels"]) != LABELS:
                raise RuntimeError(f"Thứ tự nhãn trong result.json khác LABELS: {res['labels']}")
            ag = res.get("settings", {}).get("agcnn", {})
            k = ag.get("crops", {}).get("k")
            if k is not None and int(k) != K_CROPS:
                raise RuntimeError(f"result.json ghi {k} vùng / ảnh, backend dựng cho lưới {GRID_N}x{GRID_N} = {K_CROPS} vùng "
                                   "-> kiểm tra lại thư mục b7_agcnn_grid16_attn")
            if ag.get("mil_pool", "attn") != "attn":
                raise RuntimeError(f"result.json ghi mil_pool = {ag.get('mil_pool')!r}, backend chỉ hỗ trợ 'attn'")
            self.auc_macro = float(res.get("auc_macro", self.auc_macro))
            hw = ag.get("heat_weight_local")
            if hw and len(hw) == len(LABELS):
                self.hw_l = np.array(hw, "float32")
        else:
            log(f"[{self.key}] Không thấy {self.f_result} -> dùng trọng số heat map dự phòng")

    def _load_fusion(self):
        """Đầu gộp (phần 3): kernel 2816x14, bias 14 và attention CỐ ĐỊNH của phần 2 (attn_V, attn_bV, attn_wa),
        đọc thẳng theo tên từ file .h5 (HEAD.save_weights, lớp 'fusion')."""
        import h5py

        with h5py.File(self.f_fusion, "r") as f:
            if "fusion" not in f:
                raise RuntimeError(f"{self.f_fusion} không có lớp 'fusion' (không phải đầu gộp của phần 3)")
            g = f["fusion"]
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in g.attrs["weight_names"]]
            w = {n.split("/")[-1].split(":")[0]: np.asarray(g[n], "float32") for n in names}
        missing = [n for n in ("kernel", "bias", "attn_V", "attn_bV", "attn_wa") if n not in w]
        if missing:
            raise RuntimeError(f"{self.f_fusion} thiếu {missing}. File này là đầu gộp bước 7 (max qua 3 vùng)? "
                               "Bước 8 cần đầu gộp có attention (output b7_agcnn_grid16_attn).")
        W_F, B_F = w["kernel"], w["bias"]
        assert W_F.shape == (2 * D_FEAT, len(LABELS)), W_F.shape
        self.WF_G, self.WF_L, self.B_F = W_F[:D_FEAT], W_F[D_FEAT:], B_F
        self.ATTN = {k[len("attn_"):]: v for k, v in w.items() if k.startswith("attn_")}
        assert self.ATTN["V"].shape[0] == D_FEAT and self.ATTN["wa"].shape[1] == len(LABELS), \
            (self.ATTN["V"].shape, self.ATTN["wa"].shape)

    def load(self):
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        import tensorflow as tf
        from .layers import build_b0_msa

        tf.keras.mixed_precision.set_global_policy("float32")
        self._load_metadata()
        self._load_fusion()
        n = len(LABELS)

        # Nhánh toàn cục = mô hình bước 6b
        gm = build_b0_msa(n, "global_b0_msa")
        gm.load_weights(str(self.f_global))
        self.feat_global = tf.keras.Model(gm.input, gm.get_layer("msa_concat").output)
        self.W_CLS, self.B_CLS = [w.astype("float32") for w in gm.get_layer("predictions").get_weights()]

        # Nhánh cục bộ MIL (phần 2): cùng kiến trúc, chạy trên từng vùng lưới
        lm = build_b0_msa(n, "local_b0_msa")
        lm.load_weights(str(self.f_local))
        self.feat_local = tf.keras.Model(lm.input, lm.get_layer("msa_concat").output)
        self.W_LOC, self.B_LOC = [w.astype("float32") for w in lm.get_layer("predictions").get_weights()]

        self.hw_g = 1.0 - self.hw_l
        self._tf = tf

        # khởi động đồ thị (lần gọi đầu chậm)
        self._run(self.feat_global, _to_rgb_batch([np.zeros((S, S), np.uint8)]))
        self._run(self.feat_local, _to_rgb_batch([np.zeros((S, S), np.uint8)] * K_CROPS))

    def _run(self, model, x):
        return np.asarray(model(x, training=False), "float32")

    # ------------------------------------------------------------------
    def _predict(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        gray, (h0, w0) = decode_to_gray224(image_bytes)

        # 1) nhánh toàn cục (6b): feature map 7x7x1408, đặc trưng GAP g
        F = self._run(self.feat_global, _to_rgb_batch([gray]))               # 1 x 7 x 7 x 1408
        G = F.mean(axis=(1, 2))[0]                                             # 1408
        Fc = clean_cells(F, OUTLIER_CELLS_GLOBAL)[0]                           # chỉ dùng cho heat map

        # 2) 16 vùng lưới cố định 4x4, phóng lên 224
        crops = [cut_and_resize(gray, x0, y0, side) for (x0, y0, side) in self.boxes]

        # 3) nhánh cục bộ trên 16 vùng + attention riêng từng bệnh (cố định, của phần 2)
        FL = self._run(self.feat_local, _to_rgb_batch(crops))                 # 16 x 7 x 7 x 1408
        L = FL.mean(axis=(1, 2))                                               # 16 x 1408
        A = attention(L, self.ATTN)                                            # 16 x 14, tổng theo vùng = 1

        # 4) nhánh gộp: z_c = g W_F,g + sum_j a_jc (l_j W_F,l) + b
        pg = G @ self.WF_G                                                     # 14
        pl = L @ self.WF_L                                                     # 16 x 14
        prob = _sigmoid(pg + (A * pl).sum(axis=0) + self.B_F)
        self.last_debug = {                                                    # cho scripts/verify_efficientnet.py
            "p_global_6b": _sigmoid(G @ self.W_CLS + self.B_CLS),
            "p_local": _sigmoid((A * (L @ self.W_LOC + self.B_LOC)).sum(axis=0)),
            "p_fused": prob,
            "attention": A,
        }

        # 5) heat map bước 8 cho các bệnh có xác suất cao nhất; vùng quyết định = argmax_j a_jk * logit vùng j
        contrib = A * pl                                                       # 16 x 14
        order = np.argsort(-prob)
        heatmaps = {}
        for k in order[:TOP_K_HEATMAPS]:
            heatmaps[LABELS[k]] = _heat_png_data_url(self._heat(Fc, FL, int(np.argmax(contrib[:, k])), int(k)))

        regions = []
        for k in order[:TOP_K_REGIONS]:
            j = int(np.argmax(contrib[:, k]))
            x0, y0, side = self.boxes[j]
            regions.append({"x": x0 / S, "y": y0 / S, "size": side / S, "disease": LABELS[int(k)],
                            "cell": j, "row": j // GRID_N, "col": j % GRID_N,
                            "attention": round(float(A[j, k]), 4), "prob": round(float(prob[k]), 4)})

        labels = [{
            "key": LABELS[k],
            "vi": LABELS_VI[LABELS[k]],
            "prob": round(float(prob[k]), 6),
            "threshold": round(float(self.thresholds[k]), 4),
            "positive": bool(prob[k] >= self.thresholds[k]),
        } for k in order]
        return {
            "model": self.key,
            "model_name": self.display_name,
            "model_detail": f"EfficientNet-B0 + MSA + AG-CNN, MIL lưới {GRID_N}x{GRID_N} + attention (bước 8)",
            "auc_macro": self.auc_macro,
            "labels": labels,
            "positives": [l for l in labels if l["positive"]],
            "is_no_finding": not any(l["positive"] for l in labels),
            "heatmaps": heatmaps,
            "crops": regions,
            "grid": {"n": GRID_N, "boxes": [{"x": x0 / S, "y": y0 / S, "size": s / S} for (x0, y0, s) in self.boxes]},
            "original_size": [int(w0), int(h0)],
            "timing_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _heat(self, Fc, FL, j, k):
        """Heat map của bệnh k (notebook phần 3, cell 45, Step8Heat.maps):
        wg_k * phần toàn cục + wl_k * phần cục bộ (vùng j = vùng có a_jk * logit lớn nhất, đặt đúng chỗ trên ảnh)."""
        tf = self._tf
        up = lambda c, h, w: tf.image.resize(np.asarray(c, "float32")[..., None], (h, w), method="bilinear").numpy()[..., 0]
        n01 = lambda h: np.maximum(h, 0) / (np.maximum(h, 0).max() + 1e-12)
        x0, y0, side = self.boxes[j]
        w, h = min(side, S - x0), min(side, S - y0)
        fl = clean_cells(FL[j:j + 1], OUTLIER_CELLS_LOCAL)[0]
        local = np.zeros((S, S), "float32")
        local[y0:y0 + h, x0:x0 + w] = up(fl @ self.WF_L[:, k], h, w)
        glob = up(Fc @ self.WF_G[:, k], S, S)
        return self.hw_g[k] * n01(glob) + self.hw_l[k] * n01(local)
