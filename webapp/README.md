# PneumoAI — Web dự đoán bệnh phổi từ X-quang

Website phân loại 14 bệnh NIH ChestX-ray14 từ ảnh X-quang ngực, kèm phần đề xuất hướng điều trị (RAG + LLM).

| Mô hình | Trạng thái | Ghi chú |
|---|---|---|
| **EfficientNet** | đã tích hợp | EfficientNet-B0 **bước 8 (B7-G16-ATTN)**: Aug + ES + Focal + lớp dense MSA + AG-CNN hai nhánh, nhánh cục bộ MIL trên lưới 4×4 gộp bằng attention. AUC-ROC macro test = **0.8310** |
| ResNet | sắp có | giao diện hiển thị "đang phát triển" |
| DenseNet | sắp có | giao diện hiển thị "đang phát triển" |
| RAG + LLM | bản minh hoạ | luật viết sẵn qua `/api/rag`, `/api/chat`; chừa chỗ cho OpenAI / Gemini |

## Cài đặt (Windows)

```powershell
cd d:\pbl6\EfficientnetB0-result\webapp
py -3.13 -m venv .venv          # TensorFlow chưa hỗ trợ Python 3.14
.venv\Scripts\python -m pip install -r backend\requirements.txt
```

Tải trọng số từ Output Kaggle, đặt theo [backend/weights/efficientnet/README.md](backend/weights/efficientnet/README.md).

## Chạy

```powershell
cd d:\pbl6\EfficientnetB0-result\webapp
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

Mở http://localhost:8000 (không mở trực tiếp file `index.html`, vì trang cần gọi API).
Thiếu trọng số thì server vẫn chạy, giao diện báo rõ file nào còn thiếu.

## Kiểm tra mô hình khớp với Kaggle

Đặt thêm `pred_test_val_auc.npy`, `test_index.csv` (thư mục `b7_agcnn_grid16_attn`), tuỳ chọn `pred_test_val_auc.npy` (thư mục `b7_local_grid16_attn`) và `pred_test.npy` (thư mục `focal_msa`), rồi chạy với vài ảnh test NIH bản 224:

```powershell
.venv\Scripts\python -m scripts.verify_efficientnet --images D:\duong\dan\anh_test_224 --n 20
```

## Pipeline suy luận EfficientNet (bước 8)

1. Ảnh → xám → 224×224, thang 0–255 (EfficientNet tự chuẩn hoá).
2. Nhánh toàn cục (mô hình bước 6b) → đặc trưng g 1408 chiều.
3. Lưới **cố định 4×4 = 16 vùng** vuông 90 px (40% cạnh ảnh, chồng 1/2, phủ toàn ảnh), phóng lên 224. Không dùng CAM để cắt.
4. Nhánh cục bộ MIL (cùng kiến trúc 6b) trên 16 vùng → 16 × 1408 đặc trưng l_j; **attention riêng từng bệnh** `a_jc = softmax_j(w_c·tanh(V·l_j + b_V))`.
5. Nhánh gộp: `sigmoid(W_g·g + Σ_j a_jc·W_l·l_j + b)`; dương tính khi vượt **ngưỡng F1 riêng từng bệnh** (chọn trên validation).
6. Heat map = tổ hợp phần toàn cục và phần cục bộ của logit gộp; phần cục bộ lấy từ vùng có `a_jc·logit` lớn nhất (như notebook phần 3, cell 45).
7. "Vùng AG-CNN" trên giao diện = vùng lưới quyết định (đóng góp lớn nhất) của 3 bệnh nghi nhất, kèm trọng số attention.

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/models` | danh sách mô hình + trạng thái (`ready`, `loading`, `missing_weights`, `error`, `coming_soon`) |
| `POST /api/predict` | multipart `file`, `model` → xác suất 14 bệnh, ngưỡng, heat map top 5, vùng lưới quyết định của 3 bệnh nghi nhất (`crops`), lưới 16 vùng (`grid`). 501 nếu mô hình chưa có, 503 nếu chưa nạp |
| `POST /api/rag` | `{model_name, positives, is_no_finding}` → tóm tắt, hướng xử trí, nguồn |
| `POST /api/chat` | `{question, prediction}` → câu trả lời + nguồn |

## Bổ sung về sau

- **ResNet / DenseNet**: viết lớp kế thừa `BaseChestModel` trong `backend/models/` (xem `efficientnet_agcnn.py`), rồi thay `PlannedModel` trong `backend/models/registry.py`. Frontend tự nhận, không cần sửa.
- **RAG + LLM thật**: cài `OpenAIClient` / `GeminiClient` trong `backend/rag/llm.py` (retriever + prompt), chạy với `LLM_PROVIDER=openai` (hoặc `gemini`) và API key tương ứng. Giữ định dạng trả về để frontend không phải sửa.

> Công cụ hỗ trợ nghiên cứu, không thay thế chẩn đoán của bác sĩ.
