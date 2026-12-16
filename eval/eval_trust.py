"""Kiểm chứng trust score: nó có phân biệt được câu trả lời đúng và câu sai/bịa không?

Không tốn lượt gọi API. Dữ liệu thử:
- Câu đúng: đáp án tham chiếu trong questions.jsonl (bám tài liệu).
- Câu lạc đề: đáp án của một câu hỏi khác, ghép với tài liệu của câu hỏi này.
- Câu sai chi tiết: đáp án tham chiếu bị đổi số hoặc đảo nghĩa (tăng <-> giảm, ...).
- Câu trả lời thật của hệ thống (nếu đã chạy eval_answers), nhãn theo điểm giám khảo.

Chỉ số chính là AUROC: xác suất một câu đúng được chấm điểm cao hơn một câu sai
(0.5 = đoán bừa, 1.0 = phân biệt hoàn hảo).

Chạy:  python -m eval.eval_trust
"""

import argparse
import json
import re
import time

from src.retrieve import retrieve
from src.trust import STATS, trust_score

from .common import RESULTS_DIR, load_questions, markdown_table

SWAPS = [("tăng", "giảm"), ("cao", "thấp"), ("trực tiếp", "gián tiếp"), ("phải", "trái"),
         ("(+)", "(−)"), ("thuận", "nghịch"), ("lớn", "nhỏ"), ("dư cung", "dư cầu"), ("mua", "bán")]


def perturb(text: str) -> str:
    """Đổi chi tiết: số đầu tiên nhân lên, và đảo cặp từ trái nghĩa đầu tiên tìm thấy."""
    changed = re.sub(r"\d+(?:[.,]\d+)*", lambda m: str(int(re.sub(r"\D", "", m.group())) * 3 + 7), text, count=1)
    for a, b in SWAPS:
        if a in changed:
            return changed.replace(a, b, 1)
        if b in changed:
            return changed.replace(b, a, 1)
    return changed


def auroc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def load_system_answers() -> list[dict]:
    records = []
    for path in sorted(RESULTS_DIR.glob("answers_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("answerable") and record.get("found") and record.get("correctness") is not None:
                records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="chỉ dùng N câu hỏi đầu (để thử nhanh)")
    args = parser.parse_args()

    questions = [q for q in load_questions() if q["answerable"]][:args.limit]
    contexts = {q["id"]: retrieve(q["question"], k=5) for q in questions}

    samples = []  # (nhóm, nhãn đúng?, id, câu trả lời)
    for i, q in enumerate(questions):
        other = questions[(i + len(questions) // 2) % len(questions)]
        samples.append(("Đáp án đúng", True, q["id"], q["answer"]))
        samples.append(("Lạc đề", False, q["id"], other["answer"]))
        wrong = perturb(q["answer"])
        if wrong != q["answer"]:
            samples.append(("Sai chi tiết", False, q["id"], wrong))
    ids = {q["id"] for q in questions}
    for record in load_system_answers():
        if record["id"] in ids:
            samples.append(("Trả lời thật của hệ thống", record["correctness"] >= 1, record["id"], record["answer"]))

    results, start = [], time.perf_counter()
    for n, (group, label, qid, answer) in enumerate(samples, start=1):
        question = next(q for q in questions if q["id"] == qid)
        # đáp án soạn tay không có [n], nên chỉ tính trích dẫn cho câu trả lời thật
        trust = trust_score(question["question"], answer, contexts[qid],
                            use_citation=group == "Trả lời thật của hệ thống")
        results.append({"group": group, "label": label, "id": qid, "answer": answer, **trust})
        elapsed = time.perf_counter() - start
        remaining = elapsed / n * (len(samples) - n)
        print(f"\r{n}/{len(samples)} mẫu, đã chạy {elapsed:.0f}s, còn khoảng {remaining:.0f}s   ",
              end="", flush=True)
    print()

    def scores(group=None, label=None, key="score"):
        return [(r["score"] if key == "score" else r["components"].get(key)) for r in results
                if (group is None or r["group"] == group) and (label is None or r["label"] == label)
                and r["score"] is not None]

    positives = scores(group="Đáp án đúng")
    rows = []
    for group in ["Lạc đề", "Sai chi tiết"]:
        negatives = scores(group=group)
        row = [f"Đúng vs {group}", f"{len(positives)}/{len(negatives)}", f"{auroc(positives, negatives):.3f}"]
        for key in ["support_mean", "support_min"]:
            row.append(f"{auroc(scores('Đáp án đúng', key=key), scores(group, key=key)):.3f}")
        rows.append(row)
    real_pos = scores("Trả lời thật của hệ thống", True)
    real_neg = scores("Trả lời thật của hệ thống", False)
    real_auc = auroc(real_pos, real_neg)
    rows.append(["Trả lời thật (đúng vs sai)", f"{len(real_pos)}/{len(real_neg)}",
                 f"{real_auc:.3f}" if real_auc is not None else "chưa đủ câu sai", "-", "-"])
    table = markdown_table(["So sánh", "Số câu đúng/sai", "AUROC trust", "AUROC hỗ trợ TB", "AUROC hỗ trợ min"], rows)

    level_rows = []
    for group in ["Đáp án đúng", "Lạc đề", "Sai chi tiết", "Trả lời thật của hệ thống"]:
        values = scores(group=group)
        if values:
            low = sum(v < 0.5 for v in values) / len(values)
            level_rows.append([group, len(values), f"{sum(values) / len(values):.3f}", f"{low:.1%}"])
    level_table = markdown_table(["Nhóm", "Số câu", "Trust trung bình", "Bị gắn cờ (trust < 0.5)"], level_rows)

    per_sample = (time.perf_counter() - start) / len(samples)
    speed = (f"Thời gian: {per_sample:.1f}s/mẫu; NLI chạy {STATS['pairs']} cặp trong "
             f"{STATS['nli_seconds']:.0f}s ({STATS['nli_seconds'] / max(1, STATS['pairs']):.2f}s/cặp, "
             f"kiểu số {STATS.get('dtype', '?')})")
    report = f"# Kiểm chứng trust score\n\n{table}\n\n{level_table}\n\n{speed}\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "trust.md").write_text(report, encoding="utf-8")
    with (RESULTS_DIR / "trust_details.jsonl").open("w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n" + report)


if __name__ == "__main__":
    main()
