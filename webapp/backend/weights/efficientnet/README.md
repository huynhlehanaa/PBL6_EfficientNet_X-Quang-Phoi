# Trọng số EfficientNet-B0 bước 8 (B7-G16-ATTN)

Tải từ **Output** của các notebook trên Kaggle và đặt đúng cấu trúc sau:

```
weights/efficientnet/
  focal_msa/                  <- output notebook 6 (6-efficientnetb0-aug-es-focal-msa), nhánh toàn cục (bước 6b)
    weights_val_auc.h5          BẮT BUỘC
    pred_test.npy               tuỳ chọn (scripts/verify_efficientnet.py)
  b7_local_grid16_attn/       <- output bước 8 phần 2 (8-...-agcnn-16-mil2-4), nhánh cục bộ MIL trên lưới 4x4
    weights_val_auc.h5          BẮT BUỘC (B0 + MSA của từng vùng, ~21 MB)
    pred_test_val_auc.npy       tuỳ chọn (kiểm tra)
  b7_agcnn_grid16_attn/       <- output bước 8 phần 3 (8-...-agcnn-16-mil3), nhánh gộp
    weights_val_auc.h5          BẮT BUỘC (đầu gộp 2816 -> 14 + attention 16 vùng, ~900 KB)
    thresholds.csv              nên có (ngưỡng F1 từng bệnh; thiếu thì dùng giá trị dự phòng chép từ notebook)
    result.json                 nên có (AUC, trọng số heat map; thiếu thì dùng giá trị dự phòng)
    pred_test_val_auc.npy       tuỳ chọn (kiểm tra)
    test_index.csv              tuỳ chọn (kiểm tra)
```

Chú ý:
- `b7_agcnn_grid16_attn/weights_val_auc.h5` phải chứa cả `attn_V`, `attn_bV`, `attn_wa` (attention của phần 2,
  được lưu kèm trong đầu gộp). File đầu gộp của bước 7 (`b7_agcnn_k3`, max qua 3 vùng) không dùng được.
- Không cần `attn_val_auc.npz` của phần 2: attention đã nằm trong đầu gộp.
- Output phần 1 (`b7_crops_grid16`) không cần: lưới 4x4 được tính lại trong backend.

Có thể đặt thư mục trọng số ở chỗ khác bằng biến môi trường `PNEUMOAI_WEIGHTS_DIR`
(thư mục đó chứa thư mục con `efficientnet/`).
