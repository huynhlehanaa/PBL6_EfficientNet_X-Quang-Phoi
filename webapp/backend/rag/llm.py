"""Lớp LLM trừu tượng cho phần đề xuất điều trị (RAG + LLM).

Hiện dùng MockLLM (luật viết sẵn trong knowledge.py). Chọn nhà cung cấp bằng biến môi trường:
  LLM_PROVIDER=mock    (mặc định)
  LLM_PROVIDER=openai  -> OpenAIClient  (cần OPENAI_API_KEY)  — CHƯA CÀI
  LLM_PROVIDER=gemini  -> GeminiClient  (cần GEMINI_API_KEY)  — CHƯA CÀI

Định dạng trả về (giữ nguyên khi thay bằng LLM thật để frontend không phải sửa):
  guidance(ctx) -> {summary: str, actions: [str], sources: [{key, shortTitle, category, title, meta, section, excerpt}], quick_prompts: [str]}
  chat(question, ctx) -> {text: str, sources: [...]}
ctx = {model_name, positives: [{key, vi, prob}], is_no_finding}
"""
from __future__ import annotations

import os

from . import knowledge


class LLMClient:
    name = "base"

    def guidance(self, ctx: dict) -> dict:
        raise NotImplementedError

    def chat(self, question: str, ctx: dict | None) -> dict:
        raise NotImplementedError


class MockLLM(LLMClient):
    name = "mock"

    def guidance(self, ctx):
        return knowledge.build_guidance(ctx)

    def chat(self, question, ctx):
        return knowledge.build_chat_reply(question, ctx)


class _NotImplementedLLM(LLMClient):
    """Khung cho LLM thật. Các bước cần làm khi tích hợp:
      1. Retriever: chia tài liệu y khoa (phác đồ BYT, ATS/IDSA, BTS, Fleischner...) thành đoạn, tạo embedding,
         lưu vào vector store (FAISS / Chroma); truy vấn bằng tên bệnh dương tính + câu hỏi.
      2. Prompt: đưa kết quả mô hình (bệnh, xác suất, ngưỡng) + các đoạn truy xuất; yêu cầu trả lời tiếng Việt,
         chỉ dựa trên nguồn, trích dẫn theo key nguồn, nhắc đây là công cụ hỗ trợ.
      3. Trả về đúng định dạng ở đầu file (sources lấy từ các đoạn đã truy xuất).
    """
    env_key = ""

    def __init__(self):
        if not os.environ.get(self.env_key):
            raise RuntimeError(f"Thiếu biến môi trường {self.env_key} cho {self.name}")

    def guidance(self, ctx):
        raise NotImplementedError(f"{self.name}: chưa tích hợp — xem docstring _NotImplementedLLM")

    def chat(self, question, ctx):
        raise NotImplementedError(f"{self.name}: chưa tích hợp — xem docstring _NotImplementedLLM")


class OpenAIClient(_NotImplementedLLM):
    name = "openai"
    env_key = "OPENAI_API_KEY"


class GeminiClient(_NotImplementedLLM):
    name = "gemini"
    env_key = "GEMINI_API_KEY"


_PROVIDERS = {"mock": MockLLM, "openai": OpenAIClient, "gemini": GeminiClient}
_instance: LLMClient | None = None


def get_llm() -> LLMClient:
    global _instance
    if _instance is None:
        provider = os.environ.get("LLM_PROVIDER", "mock").lower()
        cls = _PROVIDERS.get(provider)
        if cls is None:
            raise RuntimeError(f"LLM_PROVIDER không hợp lệ: {provider} (chọn: {', '.join(_PROVIDERS)})")
        _instance = cls()
    return _instance
