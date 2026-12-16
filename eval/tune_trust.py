"""Tinh chỉnh công thức trust trên kết quả đã lưu, không chạy lại mô hình.

Đọc eval/results/trust_details.jsonl (do eval_trust tạo), thử các bộ tham số và in
AUROC. Chỉ có 41 câu hỏi, nên chọn bộ tham số đơn giản, ổn định, và ghi rõ trong
README rằng tham số được chỉnh trên chính bộ đánh giá này (dễ lạc quan hơn thực tế).

Chạy:  python -m eval.tune_trust
"""

import itertools
import json
import random
import statistics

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

    grid = [({"nli": nli, "lexical": 1 - nli, "contradiction": contra}, {**WEIGHTS, "relevance": relevance})
            for nli, contra, relevance in itertools.product([0.4, 0.6, 0.8, 1.0], [0, 0.5, 1.0], [0.05, 0.15, 0.3])]
    rows = []
    for mix, weights in grid:
        nli, contra, relevance = mix["nli"], mix["contradiction"], weights["relevance"]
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
    cross_validate(records, grid)


def cross_validate(records: list[dict], grid: list, rounds: int = 50) -> None:
    """Chọn tham số trên một nửa câu hỏi, đo trên nửa còn lại: ước lượng không lạc quan."""
    records = [r for r in records if r["group"] != "Trả lời thật của hệ thống"]
    ids = sorted({r["id"] for r in records})
    results, picks = [], {}
    for seed in range(rounds):
        random.Random(seed).shuffle(ids)
        half = set(ids[:len(ids) // 2])
        train = [r for r in records if r["id"] in half]
        test = [r for r in records if r["id"] not in half]
        best = max(grid, key=lambda cfg: min(evaluate(train, *cfg)[0].values()))
        key = f"NLI {best[0]['nli']}, mâu thuẫn {best[0]['contradiction']}, liên quan {best[1]['relevance']}"
        picks[key] = picks.get(key, 0) + 1
        aucs, good = evaluate(test, *best)
        results.append((aucs["Lạc đề"], aucs["Sai chi tiết"], sum(s < 0.5 for s in good) / len(good)))

    def describe(values):
        return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"

    top, count = max(picks.items(), key=lambda item: item[1])
    print(f"\nKiểm tra chéo ({rounds} lần chia đôi câu hỏi, đo trên nửa không dùng để chọn):")
    print(f"  AUROC lạc đề: {describe([r[0] for r in results])}")
    print(f"  AUROC sai chi tiết: {describe([r[1] for r in results])}")
    print(f"  Câu đúng bị gắn cờ: {statistics.mean(r[2] for r in results):.1%}")
    print(f"  Bộ được chọn nhiều nhất: {top} ({count}/{rounds} lần)")


if __name__ == "__main__":
    main()
