"""Tinh chỉnh công thức trust trên kết quả đã lưu, không chạy lại mô hình.

Đọc eval/results/trust_details.jsonl (do eval_trust tạo), thử các bộ tham số và in
AUROC. Chỉ có 41 câu hỏi, nên chọn bộ tham số đơn giản, ổn định, và ghi rõ trong
README rằng tham số được chỉnh trên chính bộ đánh giá này (dễ lạc quan hơn thực tế).

Chạy:  python -m eval.tune_trust
"""

import itertools
import json

from src.trust import SUPPORT_MIX, WEIGHTS, combine_support

from .common import RESULTS_DIR, markdown_table
from .eval_trust import auroc


def rescore(record: dict, mix: dict, weights: dict) -> float:
    claims = record["claims"]
    scores = [combine_support(c, mix) for c in claims]
    components = {"support_mean": sum(scores) / len(scores), "support_min": min(scores)}
    for name in ("relevance", "retrieval", "citation"):
        if name in record["components"]:
            components[name] = record["components"][name]
    used = {k: weights[k] for k in components}
    return sum(used[k] * v for k, v in components.items()) / max(1e-9, sum(used.values()))


def evaluate(records, mix, weights):
    by_group = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(rescore(r, mix, weights))
    good = by_group.get("Đáp án đúng", [])
    return {g: auroc(good, by_group.get(g, [])) for g in ("Lạc đề", "Sai chi tiết")}, good


def main() -> None:
    records = [json.loads(line) for line in
               (RESULTS_DIR / "trust_details.jsonl").read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if r["score"] is not None and r["claims"] and "windows" in r["claims"][0]]
    if not records:
        raise SystemExit("Chạy python -m eval.eval_trust trước (bản có lưu điểm từng khung).")

    rows = []
    for nli, contra, relevance in itertools.product([0.4, 0.6, 0.8, 1.0], [0, 0.5, 1.0], [0.05, 0.15, 0.3]):
        mix = {"nli": nli, "lexical": 1 - nli, "contradiction": contra}
        weights = {**WEIGHTS, "relevance": relevance}
        aucs, good = evaluate(records, mix, weights)
        flagged = sum(s < 0.5 for s in good) / len(good)
        rows.append((min(aucs.values()), aucs, nli, contra, relevance, flagged))
    rows.sort(key=lambda row: row[0], reverse=True)

    default_aucs, _ = evaluate(records, SUPPORT_MIX, WEIGHTS)
    table = markdown_table(
        ["NLI/phủ từ", "Phạt mâu thuẫn", "Trọng số liên quan", "AUROC lạc đề", "AUROC sai chi tiết",
         "Câu đúng bị gắn cờ"],
        [[f"{n}/{1 - n:.1f}", c, r, f"{a['Lạc đề']:.3f}", f"{a['Sai chi tiết']:.3f}", f"{f:.1%}"]
         for _, a, n, c, r, f in rows[:10]])
    print(f"Hiện tại: {SUPPORT_MIX} -> lạc đề {default_aucs['Lạc đề']:.3f}, "
          f"sai chi tiết {default_aucs['Sai chi tiết']:.3f}\n\n10 bộ tốt nhất:\n{table}")


if __name__ == "__main__":
    main()
