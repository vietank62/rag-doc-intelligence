"""Chia đoạn theo cấu trúc, dùng chung cho slide, báo cáo, sách, bài báo.

Chạy cho mọi PDF trong một thư mục:  python -m src.chunk data
"""

import json
import re
import sys
from pathlib import Path

# Dòng tiêu đề: "# ..." hoặc cả dòng in đậm, ngắn, không kết thúc bằng ":"
HEADING = re.compile(r"^(#{1,6}\s+\S.*|\*\*[^*\n]{3,100}(?<!:)\*\*)$")


def clean_heading(line: str) -> str:
    return re.sub(r"[#*_]|</?u>", "", line).strip()


def split_blocks(text: str) -> list[str]:
    """Tách một trang thành các khối: tiêu đề, đoạn văn, bảng."""
    blocks, current = [], []

    def close():
        if current:
            blocks.append("\n".join(current))
            current.clear()

    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            close()
        elif HEADING.match(line):
            close()
            blocks.append(line)
        else:
            # bảng và văn bản thường nằm ở hai khối riêng
            if current and current[-1].startswith("|") != line.startswith("|"):
                close()
            current.append(line)
    close()
    return blocks


def pack(parts: list[str], limit: int, joiner: str) -> list[str]:
    """Ghép các mảnh liên tiếp sao cho mỗi nhóm không vượt quá limit."""
    groups = []
    for part in parts:
        if groups and len(groups[-1]) + len(joiner) + len(part) <= limit:
            groups[-1] += joiner + part
        else:
            groups.append(part)
    return groups


def split_long(block: str, limit: int) -> list[str]:
    """Cắt khối quá dài: theo dòng, rồi câu, rồi từ."""
    if len(block) <= limit:
        return [block]

    lines = block.split("\n")
    if block.startswith("|") and len(lines) > 2:
        header = "\n".join(lines[:2])  # lặp lại tiêu đề bảng ở mỗi phần
        room = limit - len(header) - 1
        if room > 0 and all(len(row) <= room for row in lines[2:]):
            return [f"{header}\n{rows}" for rows in pack(lines[2:], room, "\n")]

    for pattern, joiner in ((r"\n", "\n"), (r"(?<=[.!?;])\s+", " "), (r"\s+", " ")):
        parts = re.split(pattern, block)
        if len(parts) > 1:
            pieces = [p for part in parts for p in split_long(part, limit)]
            return pack(pieces, limit, joiner)

    return [block[i:i + limit] for i in range(0, len(block), limit)]


def tail(text: str, size: int) -> str:
    """Lấy phần cuối (trọn từ, ưu tiên trọn câu) để gối sang đoạn sau."""
    if size <= 0 or len(text) <= size:
        return ""
    end = text[-size:]
    match = re.search(r"[.!?;]\s+|\n", end) or re.search(r"\s+", end)
    end = end[match.end():].strip() if match else ""
    return "" if end.startswith("|") or "\n|" in end else end


def chunk_document(pages: list[dict], max_size: int, min_size: int, overlap: int) -> list[dict]:
    """Chia đoạn cho các trang của MỘT tài liệu."""
    source = pages[0]["source"]
    chunks, current, heading = [], [], ""  # current: (trang, tiêu đề, khối, là tiêu đề?)

    def size(items):
        return sum(len(item[2]) + 2 for item in items)

    def emit(items):
        chunks.append({
            "source": source,
            "page": items[0][0],
            "page_end": items[-1][0],
            "heading": items[0][1],
            "text": "\n\n".join(item[2] for item in items),
        })

    def flush(with_overlap):
        # tiêu đề nằm cuối đoạn được chuyển sang đoạn sau cùng nội dung của nó
        cut = len(current)
        while cut and current[cut - 1][3]:
            cut -= 1
        if not cut:
            return
        body, rest = current[:cut], current[cut:]
        emit(body)
        current[:] = rest
        if with_overlap and not rest:
            page, head, text, _ = body[-1]
            end = tail(text, overlap)
            if end:
                current.append((page, head, end, False))

    for page in pages:
        for block in split_blocks(page["text"]):
            is_heading = bool(HEADING.match(block))
            if is_heading:
                title = clean_heading(block)
                if title == heading:
                    if any(item[2] == block for item in current):
                        continue  # slide lặp lại cùng tiêu đề
                elif size(current) >= min_size:
                    flush(with_overlap=False)  # sang mục mới
                heading = title
            for piece in split_long(block, max_size - overlap - 2):
                if current and size(current) + len(piece) > max_size:
                    flush(with_overlap=not is_heading)
                    if size(current) + len(piece) > max_size:
                        # phần còn lại chỉ là tiêu đề hoặc đoạn gối vẫn quá chật
                        if any(item[3] for item in current):
                            emit(current)
                        current.clear()
                current.append((page["page"], heading, piece, is_heading))

    if current:
        emit(current)

    # gộp đoạn cuối quá ngắn vào đoạn trước
    if len(chunks) > 1 and len(chunks[-1]["text"]) < min_size:
        last, previous = chunks[-1], chunks[-2]
        if len(previous["text"]) + len(last["text"]) + 2 <= max_size:
            previous["text"] += "\n\n" + last["text"]
            previous["page_end"] = last["page_end"]
            chunks.pop()
    return chunks


def chunk_pages(pages: list[dict], max_size: int = 1200, min_size: int = 300,
                overlap: int = 150) -> list[dict]:
    """Chia thành các đoạn (kích thước tính bằng ký tự).

    Mỗi đoạn: {'id', 'source', 'page', 'page_end', 'heading', 'text', 'embed_text'}.
    'embed_text' có thêm tên tài liệu và tiêu đề, dùng khi tạo embedding và BM25.
    """
    documents = {}
    for page in pages:
        documents.setdefault(page["source"], []).append(page)

    result = []
    for source, doc_pages in documents.items():
        for number, chunk in enumerate(chunk_document(doc_pages, max_size, min_size, overlap), 1):
            context = " > ".join(x for x in (Path(source).stem, chunk["heading"]) if x)
            chunk["id"] = f"{source}#{number}"
            chunk["embed_text"] = f"{context}\n{chunk['text']}"
            result.append(chunk)
    return result


def main() -> None:
    from .parse import parse_pdf

    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    files = sorted(folder.glob("*.pdf"))
    if not files:
        sys.exit(f"Không có file PDF trong {folder}")

    pages = []
    for file in files:
        try:
            pages += parse_pdf(file)
        except Exception as error:  # một file hỏng không làm dừng cả lô
            print(f"[lỗi] {file.name}: {error}")

    chunks = chunk_pages(pages)
    output = folder / "chunks.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"{len(files)} file, {len(pages)} trang -> {len(chunks)} đoạn, đã lưu vào {output}")


if __name__ == "__main__":
    main()
