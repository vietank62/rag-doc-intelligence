# RAG Document Intelligence

Hỏi đáp trên tài liệu PDF phức tạp, có trích dẫn nguồn. Dự án đang ở bước dựng khung.

## Cài đặt

Windows: chạy `setup.bat`.

macOS/Linux:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy giao diện

```bash
streamlit run app.py
```

## Cấu trúc

```
data/            PDF gốc (không đưa lên Git)
src/parse.py     đọc PDF thành text/markdown
src/chunk.py     chia đoạn
src/index.py     embedding + vector DB
src/retrieve.py  tìm kiếm (hybrid, rerank)
src/generate.py  gọi LLM, trích dẫn nguồn
src/trust.py     trust score (làm sau)
eval/            bộ câu hỏi và script đánh giá
app.py           giao diện Streamlit
```
