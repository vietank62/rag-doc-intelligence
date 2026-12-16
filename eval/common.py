"""Hàm dùng chung cho các script đánh giá."""

import json
from pathlib import Path

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"


def load_questions(path: Path = EVAL_DIR / "questions.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def is_relevant(chunk: dict, question: dict) -> bool:
    """Đoạn đúng nếu cùng file và khoảng trang chứa ít nhất một trang nguồn."""
    for gold in question["gold"]:
        if chunk["source"] == gold["source"] and any(
                chunk["page"] <= page <= chunk.get("page_end", chunk["page"]) for page in gold["pages"]):
            return True
    return False


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)
