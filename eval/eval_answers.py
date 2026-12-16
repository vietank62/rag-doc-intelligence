"""Đánh giá câu trả lời: đúng nội dung, bám tài liệu, trích dẫn đúng trang, từ chối đúng.

Dùng LLM làm giám khảo (LLM-as-a-judge). Mỗi câu tốn khoảng 2 lượt gọi API.
Kết quả lưu dần vào eval/results/answers.jsonl; chạy lại sẽ bỏ qua câu đã chấm,
nên nếu gói miễn phí hết hạn mức thì cứ chạy lại sau.

Chạy:  python -m eval.eval_answers                 (toàn bộ)
       python -m eval.eval_answers --limit 5       (thử 5 câu)
       python -m eval.eval_answers --tag gemini-flash --delay 10
"""

import argparse
import json
import os
import re
import time

from src.generate import ask, call_llm

from .common import RESULTS_DIR, is_relevant, load_questions, markdown_table

JUDGE_SYSTEM = """Bạn là giám khảo chấm câu trả lời của một hệ thống hỏi đáp trên tài liệu.
Chỉ trả về một đối tượng JSON, không thêm gì khác, theo mẫu:
{"correctness": 1, "faithfulness": 1, "reason": "giải thích ngắn"}

- correctness: so với đáp án tham chiếu. 1 = đúng và đủ ý chính; 0.5 = đúng một phần hoặc thiếu ý quan trọng; 0 = sai hoặc không trả lời.
- faithfulness: 1 nếu mọi ý trong câu trả lời đều có trong các đoạn tài liệu được cung cấp; 0 nếu có ý không có trong tài liệu hoặc mâu thuẫn với tài liệu."""


def judge(question: dict, result: dict) -> dict:
    contexts = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(result["contexts"], 1))
    prompt = (f"Câu hỏi: {question['question']}\n\nĐáp án tham chiếu: {question['answer']}\n\n"
              f"Các đoạn tài liệu hệ thống đã dùng:\n{contexts}\n\nCâu trả lời cần chấm:\n{result['answer']}")
    raw = call_llm(prompt, model=os.getenv("JUDGE_MODEL") or None, system=JUDGE_SYSTEM)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
        return {"correctness": float(verdict["correctness"]),
                "faithfulness": float(verdict["faithfulness"]),
                "reason": str(verdict.get("reason", ""))}
    except (KeyError, ValueError, TypeError):
        return {"correctness": None, "faithfulness": None, "reason": f"Không đọc được JSON: {raw[:200]}"}


def evaluate(question: dict) -> dict:
    result = ask(question["question"])
    record = {
        "id": question["id"],
        "question": question["question"],
        "type": question["type"],
        "answerable": question["answerable"],
        "answer": result["answer"],
        "found": result["found"],
        "cited_pages": [f"{c['source']} tr.{c['page']}-{c.get('page_end', c['page'])}"
                        for c in result["citations"]],
    }
    if question["answerable"]:
        record["citation_hit"] = any(is_relevant(c, question) for c in result["citations"])
        record.update(judge(question, result) if result["found"]
                      else {"correctness": 0.0, "faithfulness": 1.0, "reason": "Hệ thống từ chối trả lời"})
    else:
        # câu ngoài tài liệu: đúng khi hệ thống từ chối thay vì bịa
        record["correct_refusal"] = not result["found"]
    return record


def mean(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.1%}" if values else "-"


def summarize(records: list[dict], tag: str) -> str:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    rows = [[
        tag,
        len(records),
        mean([r.get("correctness") for r in answerable]),
        mean([r.get("faithfulness") for r in answerable]),
        mean([float(r["citation_hit"]) for r in answerable]),
        mean([float(r["correct_refusal"]) for r in unanswerable]),
    ]]
    table = markdown_table(["Cấu hình", "Số câu", "Đúng nội dung", "Bám tài liệu",
                            "Trích dẫn đúng trang", "Từ chối đúng (câu ngoài tài liệu)"], rows)

    by_type = {}
    for r in answerable:
        by_type.setdefault(r["type"], []).append(r.get("correctness"))
    type_table = markdown_table(["Loại câu hỏi", "Số câu", "Đúng nội dung"],
                                [[t, len(v), mean(v)] for t, v in sorted(by_type.items())])
    return f"{table}\n\n### Theo loại câu hỏi\n\n{type_table}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="chỉ chấm N câu đầu (để thử)")
    parser.add_argument("--delay", type=float, default=6, help="số giây nghỉ giữa các câu (gói miễn phí)")
    parser.add_argument("--tag", default=os.getenv("LLM_MODEL", "default"),
                        help="tên cấu hình, mỗi tag lưu một file kết quả riêng")
    parser.add_argument("--allow-fallback", action="store_true",
                        help="cho phép đổi sang mô hình dự phòng (kết quả sẽ lẫn nhiều mô hình)")
    args = parser.parse_args()
    if not args.allow_fallback:
        # giữ một mô hình duy nhất để kết quả so sánh được
        os.environ["LLM_FALLBACK_MODELS"] = ""

    RESULTS_DIR.mkdir(exist_ok=True)
    safe_tag = re.sub(r"[^\w.-]", "_", args.tag)
    output = RESULTS_DIR / f"answers_{safe_tag}.jsonl"
    done = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["id"]] = record

    questions = load_questions()[:args.limit]
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(questions)} câu, đã chấm {len(questions) - len(todo)}, còn {len(todo)}")

    for number, question in enumerate(todo, start=1):
        try:
            record = evaluate(question)
        except Exception as error:
            print(f"[dừng] {question['id']}: {error}\nChạy lại lệnh sau để chấm tiếp.")
            break
        done[question["id"]] = record
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        score = record.get("correctness", record.get("correct_refusal"))
        print(f"[{number}/{len(todo)}] {question['id']} -> {score}")
        if number < len(todo):
            time.sleep(args.delay)

    records = [done[q["id"]] for q in questions if q["id"] in done]
    if records:
        report = summarize(records, args.tag)
        (RESULTS_DIR / f"answers_{safe_tag}.md").write_text(
            f"# Đánh giá câu trả lời: {args.tag}\n\n{report}\n", encoding="utf-8")
        print("\n" + report)


if __name__ == "__main__":
    main()
