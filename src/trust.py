"""Trust score: ước lượng mức đáng tin của câu trả lời, chạy trên máy, không gọi API.

Thay cho Cleanlab TLM. Kết hợp ba tín hiệu:
1. Hỗ trợ (groundedness): mỗi câu trong câu trả lời có được tài liệu "suy ra" không,
   dùng mô hình NLI đa ngôn ngữ (có tiếng Việt). Đây là tín hiệu chính chống bịa.
2. Độ liên quan khi tìm kiếm: điểm rerank cao nhất; thấp nghĩa là tài liệu có thể
   không đề cập câu hỏi.
3. Độ phủ trích dẫn: tỷ lệ câu có ghi nguồn [n] hợp lệ.

Trọng số ban đầu là giả định hợp lý; kiểm chứng bằng: python -m eval.eval_trust
"""

import math
import re
from functools import lru_cache

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
WEIGHTS = {"support_mean": 0.5, "support_min": 0.2, "retrieval": 0.15, "citation": 0.15}
LEVELS = [(0.75, "cao"), (0.5, "trung bình"), (0.0, "thấp")]
WINDOW = 600  # ký tự mỗi đoạn tiền đề, để vừa giới hạn 512 token của mô hình NLI


@lru_cache(maxsize=1)
def load_nli(model_name: str = NLI_MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    labels = {name.lower(): index for index, name in model.config.id2label.items()}
    entail = next(i for name, i in labels.items() if name.startswith("entail"))

    def entailment(pairs: list[tuple[str, str]]) -> list[float]:
        """Xác suất tiền đề (đoạn tài liệu) suy ra giả thuyết (câu trả lời)."""
        scores = []
        for start in range(0, len(pairs), 16):
            batch = pairs[start:start + 16]
            inputs = tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                               max_length=512, padding=True, return_tensors="pt")
            with torch.no_grad():
                probs = model(**inputs).logits.softmax(dim=-1)
            scores += probs[:, entail].tolist()
        return scores

    return entailment


def split_claims(answer: str) -> list[dict]:
    """Tách câu trả lời thành các ý cần kiểm tra, giữ số trích dẫn [n] của từng ý."""
    text = re.sub(r"[*_#>`]", "", answer)
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    claims = []
    for piece in pieces:
        citations = [int(n) for n in re.findall(r"\[(\d+)\]", piece)]
        sentence = re.sub(r"\s*\[\d+\]", "", piece).strip(" -•\t")
        # bỏ câu dẫn ("... như sau:") và mảnh quá ngắn
        if len(sentence) < 15 or sentence.endswith(":"):
            continue
        claims.append({"text": sentence, "citations": citations})
    return claims


def windows(text: str, size: int = WINDOW) -> list[str]:
    from .chunk import split_long
    return split_long(text, size)


def support_scores(claims: list[dict], contexts: list[dict], entailment) -> list[float]:
    """Điểm hỗ trợ của mỗi ý = xác suất suy ra cao nhất trên các đoạn nó trích dẫn
    (nếu không trích dẫn hợp lệ thì xét mọi đoạn đã tìm được)."""
    pairs, owners = [], []
    for index, claim in enumerate(claims):
        cited = [contexts[n - 1] for n in claim["citations"] if 1 <= n <= len(contexts)]
        for chunk in cited or contexts:
            for window in windows(chunk["text"]):
                pairs.append((window, claim["text"]))
                owners.append(index)
    scores = [0.0] * len(claims)
    for owner, score in zip(owners, entailment(pairs) if pairs else []):
        scores[owner] = max(scores[owner], score)
    return scores


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def trust_score(query: str, answer: str, chunks: list[dict], entailment=None,
                use_citation: bool = True) -> dict:
    """Trả về {'score' 0..1 hoặc None, 'level', 'components', 'claims'}.

    score = None khi hệ thống từ chối trả lời (không có gì để kiểm tra).
    use_citation=False bỏ thành phần trích dẫn (cho văn bản vốn không có [n]).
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
        # không có rerank thì không phạt
        "retrieval": sigmoid(max(rerank)) if rerank else 1.0,
        "citation": sum(1 for c in claims if any(1 <= n <= len(chunks) for n in c["citations"])) / len(claims),
    }
    if not use_citation:
        components.pop("citation")
    weights = {name: WEIGHTS[name] for name in components}
    score = sum(weights[name] * value for name, value in components.items()) / sum(weights.values())
    level = next(name for threshold, name in LEVELS if score >= threshold)
    return {
        "score": round(score, 3),
        "level": level,
        "components": {k: round(v, 3) for k, v in components.items()},
        "claims": claims,
    }
