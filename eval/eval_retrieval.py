"""Đánh giá bước tìm kiếm: Hit@k và MRR cho từng cách tìm. Không tốn lượt gọi LLM.

Chạy:  python -m eval.eval_retrieval
       python -m eval.eval_retrieval --no-rerank   (bỏ cấu hình có rerank, chạy nhanh hơn)
"""

import argparse
import json
import time

from src.retrieve import get_retriever

from .common import RESULTS_DIR, is_relevant, load_questions, markdown_table

CONFIGS = {
    "Vector": {"mode": "vector", "rerank": False},
    "BM25": {"mode": "bm25", "rerank": False},
    "Hybrid (RRF)": {"mode": "hybrid", "rerank": False},
    "Hybrid + Rerank": {"mode": "hybrid", "rerank": True},
}
DEPTH = 10


def first_hit(chunks: list[dict], question: dict) -> int | None:
    """Hạng (bắt đầu từ 1) của đoạn đúng đầu tiên, None nếu không có trong top DEPTH."""
    for rank, chunk in enumerate(chunks, start=1):
        if is_relevant(chunk, question):
            return rank
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    questions = [q for q in load_questions() if q["answerable"]]
    retriever = get_retriever()
    configs = {k: v for k, v in CONFIGS.items() if not (args.no_rerank and v["rerank"])}

    rows, details = [], {}
    for name, options in configs.items():
        start = time.perf_counter()
        ranks = []
        for question in questions:
            chunks = retriever.retrieve(question["question"], k=DEPTH, **options)
            ranks.append(first_hit(chunks, question))
        seconds = (time.perf_counter() - start) / len(questions)

        def hit(k):
            return sum(1 for r in ranks if r and r <= k) / len(ranks)

        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        rows.append([name, f"{hit(1):.1%}", f"{hit(3):.1%}", f"{hit(5):.1%}", f"{mrr:.3f}", f"{seconds * 1000:.0f} ms"])
        details[name] = {q["id"]: r for q, r in zip(questions, ranks)}
        print(f"{name}: Hit@5 = {hit(5):.1%}, MRR = {mrr:.3f}")

    table = markdown_table(["Cách tìm", "Hit@1", "Hit@3", "Hit@5", f"MRR@{DEPTH}", "Thời gian/câu"], rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval.md").write_text(
        f"# Đánh giá tìm kiếm ({len(questions)} câu hỏi)\n\n{table}\n", encoding="utf-8")
    (RESULTS_DIR / "retrieval_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")

    misses = [q["id"] + " " + q["question"] for q in questions
              if details[list(details)[-1]][q["id"]] is None]
    print("\n" + table)
    if misses:
        print(f"\nCâu không tìm thấy đoạn đúng trong top {DEPTH} ({list(details)[-1]}):")
        print("\n".join("  " + m for m in misses))
    print(f"\nĐã lưu vào {RESULTS_DIR}/retrieval.md")


if __name__ == "__main__":
    main()
