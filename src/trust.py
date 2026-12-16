"""Trust score: ước lượng mức đáng tin của câu trả lời, chạy trên máy, không gọi API.

Thay cho Cleanlab TLM. Kết hợp ba tín hiệu:
1. Hỗ trợ (groundedness) của từng ý trong câu trả lời, gồm:
   - NLI đa ngôn ngữ (có tiếng Việt): khung tài liệu ngắn có "suy ra" được ý không;
   - độ phủ từ: ý dùng bao nhiêu từ có trong tài liệu (NLI kém với công thức, ký hiệu);
   - khớp con số: mọi con số trong ý phải có trong tài liệu (bắt lỗi sai số liệu).
2. Độ liên quan: câu trả lời có thực sự trả lời câu hỏi không (cross-encoder chấm cặp
   câu hỏi - câu trả lời), và điểm rerank cao nhất của tài liệu tìm được.
3. Độ phủ trích dẫn: tỷ lệ câu có ghi nguồn [n] hợp lệ.

Trọng số ban đầu là giả định hợp lý; kiểm chứng bằng: python -m eval.eval_trust
"""

import math
import os
import re
import time
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # cảnh báo vô hại trên Windows

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
# Trọng số chọn bằng eval/tune_trust.py (kiểm tra chéo 50 lần chia đôi bộ câu hỏi)
WEIGHTS = {"support_mean": 0.5, "support_min": 0.2, "relevance": 0.05, "retrieval": 0.05, "citation": 0.1}
# hỗ trợ = (nli * NLI suy ra + lexical * độ phủ từ) * (1 - contradiction * NLI mâu thuẫn) * khớp số
SUPPORT_MIX = {"nli": 0.4, "lexical": 0.6, "contradiction": 0.5}
LEVELS = [(0.75, "cao"), (0.5, "trung bình"), (0.0, "thấp")]
WINDOW = 400     # ký tự mỗi khung tiền đề: NLI chính xác và nhanh hơn với văn bản ngắn
TOP_WINDOWS = 2  # mỗi ý chạy NLI với 2 khung trùng từ nhiều nhất và 1 khung ghép cả hai
BATCH_SIZE = 16
QUANTIZE = os.getenv("TRUST_QUANTIZE", "0") == "1"  # int8 trên CPU (thử nghiệm, mặc định tắt)
STATS = {"pairs": 0, "nli_seconds": 0.0}


@lru_cache(maxsize=1)
def load_nli(model_name: str = NLI_MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Ép float32: file mô hình lưu 16-bit, mà CPU tính 16-bit rất chậm (và int8 cần đầu vào float32)
    base = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32).eval()
    model = base
    if QUANTIZE:
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # API cũ nhưng vẫn chạy, chỉ báo sắp bỏ
                model = torch.ao.quantization.quantize_dynamic(base, {torch.nn.Linear}, dtype=torch.qint8)
        except Exception as error:
            print(f"[trust] không lượng tử hoá được ({error}), dùng mô hình thường")
    labels = {name.lower(): index for index, name in model.config.id2label.items()}
    entail = next(i for name, i in labels.items() if name.startswith("entail"))
    contra = next(i for name, i in labels.items() if name.startswith("contra"))

    cache: dict[tuple[str, str], tuple[float, float]] = {}
    STATS["dtype"] = str(next(base.parameters()).dtype)

    def entailment(pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        """(xác suất suy ra, xác suất mâu thuẫn) của tiền đề (đoạn tài liệu) với giả thuyết."""
        nonlocal model
        start_time = time.perf_counter()
        todo = sorted({pair for pair in pairs if pair not in cache}, key=lambda p: len(p[0]) + len(p[1]))
        STATS["pairs"] += len(todo)
        for start in range(0, len(todo), BATCH_SIZE):  # gom cặp dài gần nhau để ít đệm
            batch = todo[start:start + BATCH_SIZE]
            inputs = tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                               max_length=256, padding=True, return_tensors="pt")
            with torch.inference_mode():
                try:
                    logits = model(**inputs).logits
                except RuntimeError as error:
                    if model is base:
                        raise
                    print(f"[trust] mô hình int8 lỗi ({error}), chuyển về float32")
                    model = base
                    logits = model(**inputs).logits
            probs = logits.float().softmax(dim=-1)
            cache.update(zip(batch, zip(probs[:, entail].tolist(), probs[:, contra].tolist())))
        STATS["nli_seconds"] += time.perf_counter() - start_time
        return [cache[pair] for pair in pairs]

    return entailment


def split_claims(answer: str) -> list[dict]:
    """Tách câu trả lời thành các ý cần kiểm tra, giữ số trích dẫn [n] của từng ý."""
    text = re.sub(r"[*_#>`]", "", answer)
    pieces = re.split(r"(?<=[.!?;])\s+|\n+", text)
    claims = []
    for piece in pieces:
        citations = [int(n) for n in re.findall(r"\[(\d+)\]", piece)]
        sentence = re.sub(r"\s*\[\d+\]", "", piece).strip(" -•\t")
        # bỏ câu dẫn ("... như sau:") và mảnh quá ngắn
        if len(sentence) < 15 or sentence.endswith(":"):
            continue
        claims.append({"text": sentence, "citations": citations})
    return claims


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def numbers(text: str) -> set[str]:
    return {re.sub(r"[.,]", "", n) for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def overlap(claim: str, text: str) -> float:
    """Tỷ lệ từ của ý xuất hiện trong văn bản."""
    claim_words = words(claim)
    return len(claim_words & words(text)) / max(1, len(claim_words))


def combine_support(part: dict, mix: dict = SUPPORT_MIX) -> float:
    """Gộp các tín hiệu của một ý thành điểm hỗ trợ 0..1 (tách riêng để dễ tinh chỉnh)."""
    if not part["numbers_ok"]:
        return 0.0
    windows = part["windows"] or [(0.0, 0.0)]
    best_entail = max(e for e, _ in windows)
    worst_contra = max(c for _, c in windows)
    score = mix["nli"] * best_entail + mix["lexical"] * part["lexical"]
    return score * (1 - mix["contradiction"] * worst_contra)


def support_scores(claims: list[dict], contexts: list[dict], entailment) -> list[float]:
    """Điểm hỗ trợ của mỗi ý, xét các đoạn nó trích dẫn (không có trích dẫn hợp lệ thì
    xét mọi đoạn đã tìm được). NLI chỉ chạy trên vài khung ngắn trùng từ nhiều nhất."""
    from .chunk import split_long

    pairs, owners = [], []
    for index, claim in enumerate(claims):
        cited = [contexts[n - 1] for n in claim["citations"] if 1 <= n <= len(contexts)]
        sources = cited or contexts
        windows = [w for chunk in sources for w in split_long(chunk["text"], WINDOW)]
        best = sorted(windows, key=lambda w: overlap(claim["text"], w), reverse=True)[:TOP_WINDOWS]
        if len(best) > 1:
            best.append(" ".join(best))  # ý gộp thông tin từ hai chỗ
        for window in best:
            pairs.append((window, claim["text"]))
            owners.append(index)
        source_text = " ".join(chunk["text"] for chunk in sources)
        claim.update({"lexical": round(overlap(claim["text"], source_text), 3),
                      "numbers_ok": numbers(claim["text"]) <= numbers(source_text),
                      "windows": []})

    for owner, (entail, contra) in zip(owners, entailment(pairs) if pairs else []):
        claims[owner]["windows"].append([round(entail, 4), round(contra, 4)])

    scores = []
    for claim in claims:
        claim["nli"] = max((e for e, _ in claim["windows"]), default=0.0)
        claim["contradiction"] = max((c for _, c in claim["windows"]), default=0.0)
        scores.append(combine_support(claim))
    return scores


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def answer_relevance(query: str, answer: str) -> float:
    """Câu trả lời có nhắm vào câu hỏi không, chấm bằng cross-encoder của bước rerank."""
    from .retrieve import DEFAULT_RERANKER, load_reranker
    return sigmoid(float(load_reranker(DEFAULT_RERANKER).predict([(query, answer)])[0]))


def trust_score(query: str, answer: str, chunks: list[dict], entailment=None,
                use_citation: bool = True, use_relevance: bool = True) -> dict:
    """Trả về {'score' 0..1 hoặc None, 'level', 'components', 'claims'}.

    score = None khi hệ thống từ chối trả lời (không có gì để kiểm tra).
    use_citation=False bỏ thành phần trích dẫn (cho văn bản vốn không có [n]).
    use_relevance=False không nạp cross-encoder (bản demo nhẹ RAM).
    """
    from .generate import NOT_FOUND
    if not chunks or NOT_FOUND.rstrip(".") in answer:
        return {"score": None, "level": "từ chối", "components": {}, "claims": []}

    claims = split_claims(answer)
    if not claims:
        return {"score": 0.0, "level": "thấp", "components": {}, "claims": []}

    scores = support_scores(claims, chunks, entailment or load_nli())
    for claim, score in zip(claims, scores):
        claim["support"] = round(score, 3)

    rerank = [c["rerank_score"] for c in chunks if "rerank_score" in c]
    components = {
        "support_mean": sum(scores) / len(scores),
        "support_min": min(scores),
        "relevance": answer_relevance(query, " ".join(c["text"] for c in claims)) if use_relevance else None,
        "retrieval": sigmoid(max(rerank)) if rerank else None,  # không rerank thì bỏ thành phần này
        "citation": sum(1 for c in claims if any(1 <= n <= len(chunks) for n in c["citations"])) / len(claims),
    }
    if not use_citation:
        components.pop("citation")
    components = {name: value for name, value in components.items() if value is not None}
    weights = {name: WEIGHTS[name] for name in components}
    score = sum(weights[name] * value for name, value in components.items()) / sum(weights.values())
    level = next(name for threshold, name in LEVELS if score >= threshold)
    return {
        "score": round(score, 3),
        "level": level,
        "components": {k: round(v, 3) for k, v in components.items()},
        "claims": claims,
    }
