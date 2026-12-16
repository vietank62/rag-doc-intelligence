"""Giao diện hỏi đáp trên tài liệu PDF, có trích dẫn và đánh giá độ tin cậy.

Chạy:  streamlit run app.py
"""

import os
import re
import time
from pathlib import Path

import streamlit as st

from src.chunk import chunk_pages
from src.generate import QuotaExhausted, ask, pages_of
from src.index import COLLECTION, PERSIST_DIR, build_index
from src.parse import parse_pdf
from src.retrieve import get_retriever

DATA_DIR = Path("data")
LEVEL_COLORS = {"cao": "green", "trung bình": "orange", "thấp": "red", "từ chối": "gray"}
COMPONENT_NAMES = {
    "support_mean": "Mức tài liệu hỗ trợ các ý (trung bình)",
    "support_min": "Ý được hỗ trợ yếu nhất",
    "relevance": "Câu trả lời đúng trọng tâm câu hỏi",
    "retrieval": "Tài liệu tìm được liên quan",
    "citation": "Tỷ lệ ý có trích dẫn",
}

st.set_page_config(page_title="RAG Document Intelligence", page_icon="📄", layout="wide")


# ---------- Tài liệu ----------

def safe_name(name: str) -> str:
    stem = re.sub(r"[^\w\s.-]", "", Path(name).stem).strip() or "tai_lieu"
    return f"{stem}.pdf"


def indexed_documents() -> dict[str, int]:
    """Số đoạn đã lập chỉ mục của mỗi file."""
    import chromadb
    try:  # chỉ đọc, không tạo hay xoá collection
        collection = chromadb.PersistentClient(path=PERSIST_DIR).get_collection(COLLECTION)
        metadatas = collection.get(include=["metadatas"])["metadatas"]
    except Exception:
        return {}
    counts = {}
    for meta in metadatas:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return dict(sorted(counts.items()))


def process_documents() -> None:
    """Đọc, chia đoạn và đồng bộ chỉ mục với các PDF trong thư mục data/."""
    files = sorted(DATA_DIR.glob("*.pdf"))
    progress = st.progress(0.0, text="Đang đọc tài liệu...")
    pages, failed = [], []
    for number, file in enumerate(files, start=1):
        progress.progress(number / (len(files) + 1), text=f"Đang đọc {file.name} ({number}/{len(files)})")
        try:
            pages += parse_pdf(file)
        except Exception as error:
            failed.append(f"{file.name}: {error}")

    progress.progress(len(files) / (len(files) + 1), text="Đang tạo embedding và lập chỉ mục...")
    chunks = chunk_pages(pages) if pages else []
    stats = build_index(chunks, PERSIST_DIR)
    get_retriever.cache_clear()  # BM25 và danh sách đoạn phải nạp lại theo chỉ mục mới
    progress.empty()

    st.session_state.notice = (
        f"Đã xử lý {len(files)} file, {len(pages)} trang, {len(chunks)} đoạn "
        f"(mới hoặc cập nhật {stats['added']}, giữ nguyên {stats['kept']}, xoá {stats['removed']})."
    )
    if failed:
        st.session_state.notice += " Không đọc được: " + "; ".join(failed)


def sidebar() -> tuple[set[str] | None, int, bool]:
    st.sidebar.header("📂 Tài liệu")
    uploads = st.sidebar.file_uploader("Tải PDF lên", type="pdf", accept_multiple_files=True)
    if st.sidebar.button("Xử lý tài liệu", type="primary", use_container_width=True):
        DATA_DIR.mkdir(exist_ok=True)
        for upload in uploads or []:
            (DATA_DIR / safe_name(upload.name)).write_bytes(upload.getbuffer())
        process_documents()
        st.rerun()

    if st.session_state.get("notice"):
        st.sidebar.success(st.session_state.notice)

    documents = indexed_documents()
    if not documents:
        st.sidebar.info("Chưa có tài liệu. Tải PDF lên rồi bấm **Xử lý tài liệu**.")
        return None, 5, True

    st.sidebar.caption(f"{len(documents)} tài liệu, {sum(documents.values())} đoạn đã lập chỉ mục")
    for name, count in documents.items():
        left, right = st.sidebar.columns([5, 1])
        left.write(f"📄 {name} · {count} đoạn")
        if right.button("✕", key=f"delete-{name}", help=f"Xoá {name}"):
            (DATA_DIR / name).unlink(missing_ok=True)
            process_documents()
            st.rerun()

    st.sidebar.header("⚙️ Cài đặt")
    selected = st.sidebar.multiselect("Chỉ hỏi trong các tài liệu", list(documents),
                                      placeholder="Tất cả tài liệu")
    k = st.sidebar.slider("Số đoạn đưa cho LLM", 3, 10, 5)
    with_trust = st.sidebar.toggle("Đánh giá độ tin cậy", value=True,
                                   help="Kiểm tra từng ý với tài liệu bằng mô hình NLI chạy trên máy")
    return (set(selected) or None), k, with_trust


# ---------- Hiển thị câu trả lời ----------

def show_trust(trust: dict) -> None:
    level = trust["level"]
    color = LEVEL_COLORS.get(level, "gray")
    if trust["score"] is None:
        st.markdown(f":{color}[**Độ tin cậy: không áp dụng**] (hệ thống từ chối vì tài liệu không đủ thông tin)")
        return

    st.markdown(f":{color}[**Độ tin cậy: {trust['score']:.0%} ({level})**]")
    flagged = [c for c in trust["claims"] if c.get("support", 1) < 0.5]
    if flagged:
        st.warning("Các ý sau **chưa được tài liệu xác nhận rõ**, nên kiểm tra lại với nguồn:\n\n"
                   + "\n".join(f"- {c['text']}" for c in flagged))

    with st.expander("Vì sao có điểm này?"):
        for name, value in trust["components"].items():
            st.progress(min(1.0, max(0.0, value)), text=f"{COMPONENT_NAMES.get(name, name)}: {value:.0%}")
        st.markdown("**Từng ý trong câu trả lời**")
        for claim in trust["claims"]:
            icon = "✅" if claim["support"] >= 0.5 else "⚠️"
            details = f"NLI suy ra {claim['nli']:.0%}, mâu thuẫn {claim['contradiction']:.0%}, phủ từ {claim['lexical']:.0%}"
            if not claim["numbers_ok"]:
                details += ", **có con số không thấy trong tài liệu**"
            st.markdown(f"{icon} {claim['text']}  \n<small>Hỗ trợ {claim['support']:.0%} · {details}</small>",
                        unsafe_allow_html=True)


def show_sources(result: dict) -> None:
    cited = {c["number"] for c in result["citations"]}
    with st.expander(f"Nguồn ({len(result['citations'])} đoạn được trích dẫn / {len(result['contexts'])} đoạn tìm được)"):
        for number, chunk in enumerate(result["contexts"], start=1):
            mark = "📌" if number in cited else "▫️"
            st.markdown(f"{mark} **[{number}] {chunk['source']}, {pages_of(chunk)}**: {chunk['heading']}")
            st.caption(chunk["text"][:600] + ("…" if len(chunk["text"]) > 600 else ""))


def show_answer(result: dict) -> None:
    if result.get("error"):
        st.error(result["error"])
        return
    st.markdown(result["answer"])
    if "trust" in result:
        show_trust(result["trust"])
    show_sources(result)
    st.caption(f"⏱ {result['seconds']:.1f} giây")


# ---------- Trang chính ----------

def main() -> None:
    st.title("📄 RAG Document Intelligence")
    st.caption("Hỏi đáp trên tài liệu PDF, có trích dẫn trang và đánh giá độ tin cậy của câu trả lời.")

    sources, k, with_trust = sidebar()
    if not os.getenv("GEMINI_API_KEY") and os.getenv("LLM_PROVIDER", "gemini") == "gemini":
        st.error("Chưa có GEMINI_API_KEY. Tạo file .env từ .env.example và điền key.")

    st.session_state.setdefault("messages", [])
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                show_answer(message["result"])

    question = st.chat_input("Đặt câu hỏi về tài liệu...", disabled=not indexed_documents())
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        with st.spinner("Đang tìm tài liệu và soạn câu trả lời..."):
            try:
                result = ask(question, k=k, with_trust=with_trust, sources=sources)
            except QuotaExhausted as error:
                result = {"error": f"Hết lượt gọi LLM: {error}"}
            except Exception as error:
                result = {"error": f"Có lỗi khi trả lời: {error}"}
        result["seconds"] = time.perf_counter() - start
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})


main()
