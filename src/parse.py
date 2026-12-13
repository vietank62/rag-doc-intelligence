"""Đọc PDF thành Markdown, giữ số trang để trích dẫn.

Chạy thử:  python -m src.parse data/ten_file.pdf
"""

import re
import sys
import unicodedata
from pathlib import Path

import pymupdf
import pymupdf4llm

# Khoảng hở (tính theo cỡ chữ) đủ lớn để coi là thiếu dấu cách
SPACE_GAP = 0.15


def find_glued_words(page: pymupdf.Page) -> dict[str, str]:
    """Tìm các từ bị dính do PDF không lưu dấu cách, ví dụ {'tếvĩ': 'tế vĩ'}.

    Dựa vào tọa độ: hai chữ liền nhau nhưng cách xa nhau trên trang.
    """
    fixes = {}
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            fixed, previous_end = "", None
            for span in line["spans"]:
                for char in span["chars"]:
                    x0, _, x1, _ = char["bbox"]
                    if previous_end is not None and x0 - previous_end > SPACE_GAP * span["size"]:
                        fixed += "\0"  # đánh dấu chỗ thiếu dấu cách
                    fixed += char["c"]
                    previous_end = x1
            for word in fixed.split():
                word = re.sub(r"^\W+|\W+$", "", word.strip("\0"))
                parts = word.split("\0")
                # chỉ sửa khi cả hai phía đều là chữ
                if len(parts) > 1 and all(part.isalpha() for part in parts):
                    fixes["".join(parts)] = " ".join(parts)
    return fixes


def clean_text(text: str, fixes: dict[str, str]) -> str:
    """Trả lại dấu cách bị thiếu và bỏ ký hiệu thừa."""
    text = re.sub(r"<!--.*?-->", "", text)          # ghi chú của pymupdf4llm
    text = text.replace("<br>", "\n")
    text = re.sub(r"[\ue000-\uf8ff]", "-", text)     # gạch đầu dòng Wingdings
    for glued in sorted(fixes, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(glued)}(?!\w)", fixes[glued], text)
    return unicodedata.normalize("NFC", text).strip()


def parse_pdf(path: Path) -> list[dict]:
    """Trả về danh sách trang có chữ: {'source', 'page', 'text'}."""
    path = Path(path)
    doc = pymupdf.open(path)
    # page_chunks=True: mỗi trang là một phần tử, theo đúng thứ tự trong file
    chunks = pymupdf4llm.to_markdown(
        doc,
        page_chunks=True,
        use_ocr=False,  # chưa OCR trang scan
        header=False,   # bỏ đầu trang lặp lại
        footer=False,   # bỏ chân trang, số trang
    )

    pages = []
    for number, chunk in enumerate(chunks, start=1):
        text = clean_text(chunk["text"], find_glued_words(doc[number - 1]))
        if not text:
            print(f"[cảnh báo] {path.name} trang {number}: không có chữ (trang trống hoặc scan)")
            continue
        pages.append({"source": path.name, "page": number, "text": text})
    doc.close()
    return pages


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Cách dùng: python -m src.parse data/ten_file.pdf")

    path = Path(sys.argv[1])
    pages = parse_pdf(path)

    output = path.with_suffix(".md")
    output.write_text(
        "\n\n".join(f"<!-- trang {p['page']} -->\n{p['text']}" for p in pages),
        encoding="utf-8",
    )
    print(f"Đọc được {len(pages)} trang, đã lưu vào {output}")


if __name__ == "__main__":
    main()
