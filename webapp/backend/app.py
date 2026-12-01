"""PneumoAI backend — FastAPI.

Chạy (trong thư mục webapp/):  uvicorn backend.app:app --port 8000
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")      # phải đặt trước khi bất kỳ module nào import tensorflow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # tránh lỗi "OpenBLAS memory allocation" khi máy ít bộ nhớ ảo

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from .config import FRONTEND_DIR, MAX_UPLOAD_BYTES  # noqa: E402
from .models.base import InvalidImage, ModelNotAvailable, ModelStatus  # noqa: E402
from .models.registry import MODELS, load_all_in_background  # noqa: E402
from .rag.llm import get_llm  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_all_in_background()
    yield


app = FastAPI(title="PneumoAI", version="1.0", lifespan=lifespan)


def _error(status_code: int, code: str, message: str, **extra):
    return JSONResponse(status_code=status_code, content={"code": code, "message": message, **extra})


# ----------------------------------------------------------------------------------------------
# Mô hình
# ----------------------------------------------------------------------------------------------
@app.get("/api/models")
def list_models():
    return {"models": [m.info() for m in MODELS.values()]}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form("efficientnet")):
    m = MODELS.get(model)
    if m is None:
        return _error(404, "UNKNOWN_MODEL", f"Không có mô hình '{model}'. Các mô hình: {', '.join(MODELS)}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return _error(413, "FILE_TOO_LARGE", "Ảnh vượt quá 20 MB.")
    if not data:
        return _error(400, "INVALID_IMAGE", "Tệp rỗng.")
    try:
        result = await run_in_threadpool(m.predict, data)
    except ModelNotAvailable as exc:
        if exc.status == ModelStatus.COMING_SOON:
            return _error(501, "MODEL_NOT_AVAILABLE", exc.message, model=m.info())
        return _error(503, "MODEL_NOT_READY", exc.message, model=m.info())
    except InvalidImage as exc:
        return _error(400, "INVALID_IMAGE", str(exc))
    result["image_name"] = file.filename
    return result


# ----------------------------------------------------------------------------------------------
# RAG + LLM (hiện là giả lập — xem backend/rag/llm.py)
# ----------------------------------------------------------------------------------------------
class Positive(BaseModel):
    key: str
    vi: str = ""
    prob: float


class PredictionContext(BaseModel):
    model_name: str
    positives: list[Positive] = []
    is_no_finding: bool = False


class ChatRequest(BaseModel):
    question: str
    prediction: PredictionContext | None = None


def _llm_call(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as exc:
        return _error(501, "LLM_NOT_IMPLEMENTED", str(exc))
    except RuntimeError as exc:
        return _error(503, "LLM_CONFIG_ERROR", str(exc))


@app.post("/api/rag")
def rag_guidance(ctx: PredictionContext):
    try:
        llm = get_llm()
    except RuntimeError as exc:
        return _error(503, "LLM_CONFIG_ERROR", str(exc))
    return _llm_call(llm.guidance, ctx.model_dump())


@app.post("/api/chat")
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        return _error(400, "EMPTY_QUESTION", "Câu hỏi trống.")
    try:
        llm = get_llm()
    except RuntimeError as exc:
        return _error(503, "LLM_CONFIG_ERROR", str(exc))
    return _llm_call(llm.chat, question[:2000], req.prediction.model_dump() if req.prediction else None)


# ----------------------------------------------------------------------------------------------
# Frontend tĩnh (cùng origin với API)
# ----------------------------------------------------------------------------------------------
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
