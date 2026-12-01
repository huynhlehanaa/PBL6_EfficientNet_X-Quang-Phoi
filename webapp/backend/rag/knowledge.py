"""Kho tri thức GIẢ LẬP cho phần RAG + LLM (port từ web.html).

Đây là luật viết sẵn, chưa phải truy xuất thật. Khi làm RAG thật: thay MockLLM trong llm.py bằng client
OpenAI/Gemini + retriever trên kho tài liệu; giữ nguyên định dạng trả về để frontend không phải sửa.
"""
from __future__ import annotations

DEMO_NOTE = "Dữ liệu minh hoạ — sẽ thay bằng đoạn truy xuất từ kho tài liệu khi tích hợp RAG thật"

RAG_SOURCES = {
    "byt-vp": {
        "shortTitle": "Phác đồ Bộ Y tế VN",
        "category": "Bộ Y tế Việt Nam",
        "title": "Hướng dẫn Chẩn đoán và Điều trị Viêm phổi mắc phải cộng đồng — Bộ Y tế",
        "meta": DEMO_NOTE,
        "section": "Mục 3.2 — Đánh giá thang điểm CURB-65 & lựa chọn kháng sinh",
        "excerpt": "Người bệnh có hình ảnh đám mờ đông đặc mới (Consolidation) kèm thâm nhiễm nhu mô (Infiltration) trên phim X-quang ngực và triệu chứng hô hấp cấp cần được đánh giá mức độ nặng theo thang điểm CURB-65, đo SpO2, làm công thức máu, CRP/Procalcitonin và cấy đờm trước khi khởi trị kháng sinh theo kinh nghiệm.",
    },
    "ats-idsa": {
        "shortTitle": "Hướng dẫn ATS/IDSA",
        "category": "ATS / IDSA Guideline",
        "title": "ATS/IDSA Clinical Practice Guideline: Diagnosis and Treatment of Adults with CAP",
        "meta": DEMO_NOTE,
        "section": "Phác đồ ngoại trú và đánh giá đáp ứng 48–72 giờ",
        "excerpt": "Đối với bệnh nhân ngoại trú không có bệnh đồng mắc nặng, ưu tiên sử dụng Amoxicillin hoặc Doxycycline. Trường hợp có bệnh nền tim phổi mạn tính, cân nhắc phối hợp Beta-lactam và Macrolide. Đánh giá lại đáp ứng lâm sàng sau 48–72 giờ điều trị.",
    },
    "bts-pleural": {
        "shortTitle": "Hướng dẫn BTS",
        "category": "British Thoracic Society",
        "title": "BTS Guideline for Pleural Disease",
        "meta": DEMO_NOTE,
        "section": "Siêu âm màng phổi, chọc dò dịch theo tiêu chuẩn Light, xử trí tràn khí màng phổi",
        "excerpt": "Khi X-quang lồng ngực ghi nhận tràn dịch màng phổi (Effusion) kèm xẹp phổi thụ động vùng đáy (Atelectasis), cần siêu âm màng phổi tại giường để định lượng dịch và chọc dò xét nghiệm sinh hóa (Protein, LDH theo tiêu chuẩn Light), tế bào học nhằm phân biệt dịch thấm và dịch tiết. Với tràn khí màng phổi, mức độ xử trí (theo dõi, chọc hút kim, dẫn lưu) tuỳ triệu chứng và kích thước khoang khí.",
    },
    "fleischner": {
        "shortTitle": "Fleischner Society",
        "category": "Fleischner Society",
        "title": "Fleischner Society: Thoracic Imaging Reporting & Pulmonary Nodule Management",
        "meta": DEMO_NOTE,
        "section": "Tiêu chuẩn phim X-quang ngực bình thường & theo dõi nốt mờ phổi",
        "excerpt": "Phim X-quang lồng ngực bình thường cho thấy hai phế trường sáng đối xứng, không có đám mờ đông đặc, nốt mờ hay tràn dịch; góc sườn hoành nhọn hai bên và chỉ số tim - lồng ngực dưới 0.50. Nốt mờ hoặc khối mờ phát hiện trên X-quang cần chụp CT ngực để đánh giá kích thước, đặc tính và lập kế hoạch theo dõi.",
    },
}

GENERIC_PROMPTS = [
    "Cần làm thêm xét nghiệm gì?",
    "Hướng điều trị ngoại trú hay nhập viện?",
    "Giải thích kết quả dễ hiểu cho bệnh nhân",
]


def _keys(ctx):
    return {p["key"] for p in ctx.get("positives", [])}


def _list_str(ctx):
    return ", ".join(f"{p['key']} ({p.get('vi', '')}, {100 * p['prob']:.1f}%)" for p in ctx.get("positives", []))


def _sources(keys):
    return [{"key": k, **RAG_SOURCES[k]} for k in keys if k in RAG_SOURCES]


def build_guidance(ctx: dict) -> dict:
    """ctx = {model_name, positives:[{key, vi, prob}], is_no_finding} -> {summary, actions, sources, quick_prompts}."""
    name = ctx.get("model_name", "mô hình")
    pos = _keys(ctx)
    lst = _list_str(ctx)

    if ctx.get("is_no_finding") or not pos:
        return {
            "summary": f"Mô hình {name} không ghi nhận bệnh lý nào vượt ngưỡng (No Finding — Không phát hiện bất thường) trong 14 nhãn NIH ChestX-ray14.",
            "actions": [
                "Đối chiếu triệu chứng lâm sàng: nếu người bệnh không sốt, ho hay khó thở, chưa cần chỉ định chụp cắt lớp vi tính (CT) lồng ngực.",
                "Nếu ho kéo dài trên 2 tuần dù phim X-quang bình thường, khám chuyên khoa Hô hấp hoặc đo chức năng hô hấp.",
                "Tư vấn tiêm vắc-xin cúm mùa, phế cầu định kỳ và tránh tiếp xúc khói thuốc lá, bụi mịn.",
            ],
            "sources": _sources(["fleischner"]),
            "quick_prompts": ["Kết quả No Finding có nghĩa là gì?", "X-quang bình thường nhưng vẫn ho thì làm gì?",
                              "Giải thích kết quả dễ hiểu cho bệnh nhân"],
        }

    head = f"Mô hình {name} phát hiện dấu hiệu vượt ngưỡng: {lst}. "
    if "Pneumothorax" in pos:
        return {
            "summary": head + "Hình ảnh gợi ý tràn khí màng phổi — cần được bác sĩ đánh giá khẩn để quyết định mức độ xử trí.",
            "actions": [
                "Đánh giá ngay dấu hiệu sinh tồn, SpO2, mức độ khó thở; loại trừ tràn khí áp lực (cấp cứu).",
                "Đối chiếu phim với bác sĩ chẩn đoán hình ảnh để ước lượng kích thước khoang khí; cân nhắc siêu âm hoặc CT.",
                "Mức độ xử trí (theo dõi, chọc hút kim, dẫn lưu màng phổi) do bác sĩ quyết định theo triệu chứng và kích thước.",
            ],
            "sources": _sources(["bts-pleural"]),
            "quick_prompts": GENERIC_PROMPTS,
        }
    if "Effusion" in pos:
        return {
            "summary": head + "Hình ảnh gợi ý dịch trong khoang màng phổi, có thể kèm xẹp phổi thụ động vùng đáy.",
            "actions": [
                "Siêu âm màng phổi tại giường để ước lượng lượng dịch; kết hợp siêu âm tim và định lượng NT-proBNP.",
                "Chọc dò dịch màng phổi xét nghiệm sinh hóa (Protein, LDH theo tiêu chuẩn Light), tế bào học và vi sinh.",
                "Chọc tháo dịch dưới hướng dẫn siêu âm nếu người bệnh khó thở (theo chỉ định của bác sĩ).",
            ],
            "sources": _sources(["bts-pleural", "byt-vp"]),
            "quick_prompts": GENERIC_PROMPTS,
        }
    if pos & {"Mass", "Nodule"}:
        return {
            "summary": head + "Hình ảnh gợi ý nốt mờ / khối mờ ở nhu mô phổi, cần đánh giá thêm bằng chẩn đoán hình ảnh chuyên sâu.",
            "actions": [
                "Chụp CT ngực (có thuốc cản quang nếu cần) để xác định kích thước, bờ, mật độ và vị trí tổn thương.",
                "Thu thập yếu tố nguy cơ (tuổi, hút thuốc, tiền sử ung thư) để lập kế hoạch theo dõi hoặc sinh thiết.",
                "Hội chẩn chuyên khoa Hô hấp / Ung bướu khi tổn thương có đặc điểm nghi ngờ.",
            ],
            "sources": _sources(["fleischner"]),
            "quick_prompts": GENERIC_PROMPTS,
        }
    if pos & {"Pneumonia", "Consolidation", "Infiltration"}:
        return {
            "summary": head + "Hình ảnh gợi ý tổn thương viêm nhiễm / đông đặc nhu mô phổi cần đánh giá lâm sàng sớm.",
            "actions": [
                "Đo SpO2, tần số thở, huyết áp và phân tầng nguy cơ theo thang điểm CURB-65.",
                "Làm công thức máu, CRP hoặc Procalcitonin và lấy mẫu đờm cấy vi khuẩn trước khi dùng kháng sinh.",
                "Khởi trị kháng sinh theo kinh nghiệm tuân thủ phác đồ Bộ Y tế / ATS-IDSA và đánh giá lại sau 48–72 giờ.",
            ],
            "sources": _sources(["byt-vp", "ats-idsa"]),
            "quick_prompts": GENERIC_PROMPTS,
        }
    if pos & {"Cardiomegaly", "Edema"}:
        return {
            "summary": head + "Hình ảnh gợi ý bóng tim to và/hoặc ứ dịch phổi, cần đánh giá nguyên nhân tim mạch.",
            "actions": [
                "Khám tim mạch, đo huyết áp, điện tâm đồ; định lượng NT-proBNP.",
                "Siêu âm tim để đánh giá chức năng tâm thu / tâm trương và bệnh van tim.",
                "Theo dõi cân nặng, lượng dịch vào ra; điều trị theo chỉ định của bác sĩ tim mạch.",
            ],
            "sources": [],
            "quick_prompts": GENERIC_PROMPTS,
        }
    return {
        "summary": head + "Cần bác sĩ chẩn đoán hình ảnh đọc lại phim và đối chiếu với triệu chứng lâm sàng.",
        "actions": [
            "Đối chiếu kết quả với tiền sử, triệu chứng và phim cũ (nếu có) để đánh giá tổn thương mới hay mạn tính.",
            "Cân nhắc CT ngực độ phân giải cao và đo chức năng hô hấp khi nghi bệnh phổi mạn (khí phế thũng, xơ phổi).",
            "Khám chuyên khoa Hô hấp để lập kế hoạch theo dõi và điều trị.",
        ],
        "sources": _sources(["fleischner"]),
        "quick_prompts": GENERIC_PROMPTS,
    }


def build_chat_reply(question: str, ctx: dict | None) -> dict:
    q = question.lower()
    if not ctx:
        if "nih" in q or "bệnh nào" in q:
            return {
                "text": "NIH ChestX-ray14 là bộ dữ liệu X-quang ngực đa nhãn gồm 14 bệnh lý: Xẹp phổi (Atelectasis), Bóng tim to (Cardiomegaly), Tràn dịch màng phổi (Effusion), Thâm nhiễm (Infiltration), Khối u (Mass), Nốt mờ (Nodule), Viêm phổi (Pneumonia), Tràn khí màng phổi (Pneumothorax), Đông đặc phổi (Consolidation), Phù phổi (Edema), Khí phế thũng (Emphysema), Xơ phổi (Fibrosis), Dày màng phổi (Pleural_Thickening) và Thoát vị hoành (Hernia).",
                "sources": _sources(["fleischner"]),
            }
        if "ngưỡng" in q:
            return {
                "text": "Mỗi bệnh có một ngưỡng riêng, được chọn trên tập validation sao cho F1 cao nhất (thường khoảng 0.25–0.41). Xác suất vượt ngưỡng của bệnh nào thì bệnh đó được coi là dương tính. Ngưỡng cố định 50% không phù hợp vì các bệnh hiếm (Hernia, Pneumonia…) gần như không bao giờ vượt 50%.",
                "sources": [],
            }
        return {
            "text": "Bạn vui lòng tải ảnh X-quang ngực lên ở cột bên trái và nhấn “Phân tích X-quang” để tôi có thể tư vấn sát với kết quả thực tế.",
            "sources": [],
        }

    name = ctx.get("model_name", "mô hình")
    guide = build_guidance(ctx)
    pos = _keys(ctx)
    no_finding = ctx.get("is_no_finding") or not pos

    if "xét nghiệm" in q or "cận lâm sàng" in q:
        if no_finding:
            text = f"Với kết quả No Finding từ {name}, thường chưa cần xét nghiệm hình ảnh thêm nếu không có triệu chứng; nếu ho kéo dài có thể đo chức năng hô hấp."
        else:
            text = f"Dựa trên kết quả {name}, các chỉ định cận lâm sàng gợi ý:\n" + "\n".join(f"• {a}" for a in guide["actions"])
        return {"text": text, "sources": guide["sources"]}

    if "ngoại trú" in q or "nhập viện" in q or "điều trị" in q:
        if no_finding:
            return {"text": f"Với kết quả No Finding từ {name}, người bệnh không cần nhập viện nếu dấu hiệu sinh tồn ổn định. Theo dõi tại nhà và tái khám nếu sốt, ho kéo dài hoặc khó thở.",
                    "sources": guide["sources"]}
        text = (f"Đánh giá hướng điều trị ({name}):\n"
                "• Có thể điều trị ngoại trú nếu người bệnh tỉnh táo, nhịp thở < 25 lần/phút, SpO2 ≥ 94%, huyết áp ổn định và không có bệnh nền nặng.\n"
                "• Cần nhập viện ngay nếu có dấu hiệu cảnh báo: khó thở, SpO2 < 92%, sốt cao không hạ, nghi tràn khí màng phổi hoặc tràn dịch mức độ vừa - nhiều.\n"
                "• Quyết định cuối cùng thuộc về bác sĩ điều trị sau khi thăm khám trực tiếp.")
        return {"text": text, "sources": guide["sources"]}

    if "bệnh nhân" in q or "giải thích" in q or "dễ hiểu" in q:
        if no_finding:
            text = (f"Giải thích dễ hiểu cho bệnh nhân:\n• Hệ thống AI ({name}) không ghi nhận tổn thương bất thường trên phim X-quang phổi.\n"
                    "• Bạn nên nghỉ ngơi hợp lý, uống đủ nước và đi khám nếu vẫn còn ho hoặc mệt mỏi.")
        else:
            vi = ", ".join(f"{p.get('vi', p['key'])} ({100 * p['prob']:.1f}%)" for p in ctx.get("positives", []))
            text = (f"Giải thích dễ hiểu cho bệnh nhân:\n• Hệ thống AI ({name}) phát hiện vùng bất thường trên phim X-quang gợi ý: {vi}.\n"
                    "• Đây là kết quả sàng lọc hỗ trợ ban đầu, không phải chẩn đoán. Bạn nên mang phim đến bác sĩ chuyên khoa Hô hấp để được khám và làm thêm xét nghiệm trước khi dùng thuốc.")
        return {"text": text, "sources": guide["sources"]}

    return {"text": f"Tổng hợp theo kết quả {name}:\n{guide['summary']}", "sources": guide["sources"]}
