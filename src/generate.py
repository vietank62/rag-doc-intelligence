"""Gọi LLM để trả lời dựa trên các đoạn tìm được, kèm trích dẫn nguồn.

Cấu hình trong file .env (xem .env.example):
    LLM_PROVIDER=gemini            # hoặc openai: OpenAI, DeepSeek, Ollama (API kiểu OpenAI)
    LLM_MODEL=gemini-3.5-flash
    GEMINI_API_KEY=...

Chạy:  python -m src.generate "GDP khác GNP thế nào?"
"""

import argparse
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash", "openai": "gpt-4o-mini"}
NOT_FOUND = "Không tìm thấy thông tin này trong tài liệu."

SYSTEM_PROMPT = f"""Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu.
Quy tắc:
1. Chỉ dùng thông tin trong các đoạn tài liệu được cung cấp, không dùng kiến thức bên ngoài.
2. Sau mỗi ý, ghi số đoạn làm nguồn trong ngoặc vuông, ví dụ [1] hoặc [2][3].
3. Nếu tài liệu không đủ để trả lời, chỉ viết đúng câu: "{NOT_FOUND}"
4. Trả lời bằng ngôn ngữ của câu hỏi, ngắn gọn, rõ ràng."""


def pages_of(chunk: dict) -> str:
    start, end = chunk["page"], chunk.get("page_end", chunk["page"])
    return f"tr. {start}" if start == end else f"tr. {start}-{end}"


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{n}] ({chunk['source']}, {pages_of(chunk)})\n{chunk['text']}"
        for n, chunk in enumerate(chunks, start=1)
    )
    return f"Tài liệu:\n\n{context}\n\nCâu hỏi: {question}"


# Mô hình miễn phí dự phòng: mỗi mô hình có hạn mức ngày riêng. Đặt LLM_FALLBACK_MODELS=
# (để trống) trong .env để tắt, ví dụ khi đánh giá cần giữ nguyên một mô hình.
DEFAULT_FALLBACKS = "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
_exhausted: set[str] = set()  # mô hình đã hết hạn mức trong lần chạy này


class QuotaExhausted(RuntimeError):
    pass


def _retry_seconds(error: Exception) -> float | None:
    match = re.search(r"retry(?:Delay)?[^0-9]{0,12}(\d+(?:\.\d+)?)s", str(error))
    return float(match.group(1)) if match else None


def _call_once(prompt: str, provider: str, model: str, system: str) -> str:
    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0),
        )
        return (response.text or "").strip()
    if provider == "openai":
        from openai import OpenAI  # pip install openai
        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None,
                        api_key=os.getenv("OPENAI_API_KEY", "ollama"))
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": prompt}],
        )
        return (response.choices[0].message.content or "").strip()
    raise ValueError(f"LLM_PROVIDER không hợp lệ: {provider}")


def call_llm(prompt: str, provider: str | None = None, model: str | None = None,
             retries: int = 3, system: str = SYSTEM_PROMPT) -> str:
    provider = provider or os.getenv("LLM_PROVIDER", "gemini")
    model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    fallbacks = os.getenv("LLM_FALLBACK_MODELS", DEFAULT_FALLBACKS if provider == "gemini" else "")
    candidates = [model] + [m.strip() for m in fallbacks.split(",") if m.strip() and m.strip() != model]

    problems = []
    for candidate in candidates:
        if candidate in _exhausted:
            continue
        for attempt in range(retries + 1):
            try:
                answer = _call_once(prompt, provider, candidate, system)
                if candidate != model:
                    print(f"[dùng mô hình dự phòng {candidate}]")
                return answer
            except Exception as error:
                text = str(error)
                wait = _retry_seconds(error)
                if "NOT_FOUND" in text or "404" in text:
                    problems.append(f"{candidate}: không tồn tại hoặc không có trong gói của bạn")
                    _exhausted.add(candidate)
                    break
                if "PerDay" in text or (wait is not None and wait > 120):
                    # hạn mức theo ngày: chờ vô ích, chuyển mô hình khác
                    problems.append(f"{candidate}: hết hạn mức ngày")
                    _exhausted.add(candidate)
                    break
                busy = any(code in text for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
                if not busy or attempt == retries:
                    raise
                wait = wait or 2 ** attempt * 5
                print(f"[chờ {wait:.0f}s] {candidate} đang bận hoặc vượt giới hạn mỗi phút")
                time.sleep(wait)

    raise QuotaExhausted(
        "Không còn mô hình nào gọi được: " + "; ".join(problems) +
        ". Gói miễn phí giới hạn số lượt mỗi ngày cho mỗi mô hình; hãy thử lại vào ngày mai, "
        "đổi LLM_MODEL trong .env, hoặc dùng Ollama trên máy.")


def generate_answer(query: str, chunks: list[dict], **llm_options) -> dict:
    """Trả về {'answer', 'citations', 'found'}; citations là các đoạn được trích dẫn."""
    if not chunks:
        return {"answer": NOT_FOUND, "citations": [], "found": False}

    answer = call_llm(build_prompt(query, chunks), **llm_options)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(chunks)})
    citations = [{"number": n, **chunks[n - 1]} for n in cited]
    found = NOT_FOUND.rstrip(".") not in answer
    return {"answer": answer, "citations": citations, "found": found}


def ask(question: str, k: int = 5, with_trust: bool = False, sources: set[str] | None = None,
        persist_dir: str | None = None, rerank: bool = True, **llm_options) -> dict:
    """Toàn bộ pipeline: tìm kiếm, sinh câu trả lời, (tuỳ chọn) chấm độ tin cậy.

    sources: chỉ hỏi trong các file này (None = mọi tài liệu).
    persist_dir: thư mục chỉ mục (mặc định chroma_db).
    rerank=False: bỏ cross-encoder (nhẹ RAM hơn, dùng cho bản demo)."""
    from .index import PERSIST_DIR
    from .retrieve import retrieve
    chunks = retrieve(question, k, persist_dir=persist_dir or PERSIST_DIR, sources=sources, rerank=rerank)
    result = {**generate_answer(question, chunks, **llm_options), "contexts": chunks}
    if with_trust:
        from .trust import trust_score
        result["trust"] = trust_score(question, result["answer"], chunks, use_relevance=rerank)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Hỏi đáp trên tài liệu")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--trust", action="store_true", help="chấm độ tin cậy (mô hình NLI chạy trên máy)")
    args = parser.parse_args()

    result = ask(args.question, args.k, with_trust=args.trust, provider=args.provider, model=args.model)
    print(result["answer"], "\n\nNguồn:")
    for c in result["citations"]:
        print(f"  [{c['number']}] {c['source']}, {pages_of(c)}: {c['heading']}")
    if "trust" in result:
        trust = result["trust"]
        if trust["score"] is None:
            print("\nĐộ tin cậy: không áp dụng (hệ thống từ chối trả lời)")
        else:
            print(f"\nĐộ tin cậy: {trust['score']:.2f} ({trust['level']}) {trust['components']}")
            for claim in trust["claims"]:
                if claim["support"] < 0.5:
                    print(f"  [cần kiểm tra, hỗ trợ {claim['support']:.2f}] {claim['text']}")


if __name__ == "__main__":
    main()
