"""Giao diện hỏi đáp trên tài liệu PDF, có trích dẫn và đánh giá độ tin cậy.

Chạy:  streamlit run app.py
Bản demo công khai (Streamlit Community Cloud): đặt DEMO_MODE = "1" trong Secrets.
"""

import datetime
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st

# Secrets của Streamlit Cloud -> biến môi trường (code bên dưới đọc bằng os.getenv)
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))
except Exception:  # chạy trên máy, không có secrets.toml
    pass

from src.chunk import chunk_pages
from src.generate import QuotaExhausted, ask, pages_of
from src.index import COLLECTION, PERSIST_DIR, build_index
from src.parse import parse_pdf
from src.retrieve import get_retriever

DEMO = os.getenv("DEMO_MODE") == "1"
REPO_URL = os.getenv("REPO_URL", "https://github.com/vietank62/rag-doc-intelligence")
DEMO_LIMITS = {
    "files": 3,                                                   # số PDF mỗi lần tải
    "megabytes": 10,                                              # dung lượng mỗi file
    "pages": 80,                                                  # tổng số trang mỗi phiên
    "questions": int(os.getenv("DEMO_SESSION_QUESTIONS", "8")),   # câu hỏi mỗi phiên
    "daily": int(os.getenv("DEMO_DAILY_QUESTIONS", "40")),        # câu hỏi mỗi ngày, mọi người
}
SAMPLE_DIR = Path("demo_data")
LEVEL_COLORS = {"cao": "green", "trung bình": "orange", "thấp": "red", "từ chối": "gray"}
COMPONENT_NAMES = {
    "support_mean": "Mức tài liệu hỗ trợ các ý (trung bình)",
    "support_min": "Ý được hỗ trợ yếu nhất",
    "relevance": "Câu trả lời đúng trọng tâm câu hỏi",
    "retrieval": "Tài liệu tìm được liên quan",
    "citation": "Tỷ lệ ý có trích dẫn",
}

st.set_page_config(page_title="RAG Document Intelligence", page_icon="📄", layout="wide")


# ---------- Thư mục làm việc ----------
# Trên máy: dùng data/ và chroma_db/. Bản demo: mỗi phiên một thư mục tạm riêng,
# để người xem không thấy tài liệu của nhau.

def workspace() -> tuple[Path, str]:
    if not DEMO:
        return Path("data"), PERSIST_DIR
    session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex)
    root = Path(tempfile.gettempdir()) / "rag-demo"
    root.mkdir(exist_ok=True)
    cutoff = time.time() - 6 * 3600  # dọn phiên cũ hơn 6 giờ
    for old in root.iterdir():
        if old.name != session_id and old.stat().st_mtime < cutoff:
            shutil.rmtree(old, ignore_errors=True)
    folder = root / session_id
    (folder / "data").mkdir(parents=True, exist_ok=True)
    return folder / "data", str(folder / "chroma")


DATA_DIR, INDEX_DIR = workspace()


@st.cache_resource
def daily_counter() -> dict:
    """Đếm câu hỏi trong ngày, dùng chung cho mọi phiên của bản demo."""
    return {"date": datetime.date.today(), "count": 0}


def quota_message() -> str | None:
    """Lý do không cho hỏi thêm (bản demo), hoặc None."""
    if not DEMO:
        return None
    counter = daily_counter()
    if counter["date"] != datetime.date.today():
        counter.update(date=datetime.date.today(), count=0)
    if counter["count"] >= DEMO_LIMITS["daily"]:
        return "Bản demo đã hết lượt hỏi hôm nay (giới hạn chung để không vượt hạn mức API miễn phí). Hãy quay lại vào ngày mai."
    if st.session_state.get("asked", 0) >= DEMO_LIMITS["questions"]:
        return f"Mỗi phiên demo được hỏi {DEMO_LIMITS['questions']} câu. Tải lại trang để bắt đầu phiên mới."
    return None


def count_question() -> None:
    if DEMO:
        daily_counter()["count"] += 1
        st.session_state.asked = st.session_state.get("asked", 0) + 1


# ---------- Tài liệu ----------

def safe_name(name: str) -> str:
    stem = re.sub(r"[^\w\s.-]", "", Path(name).stem).strip() or "tai_lieu"
    return f"{stem}.pdf"


def indexed_documents() -> dict[str, int]:
    """Số đoạn đã lập chỉ mục của mỗi file."""
    import chromadb
    try:  # chỉ đọc, không tạo hay xoá collection
        collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION)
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
    stats = build_index(chunks, INDEX_DIR)
    get_retriever.cache_clear()  # BM25 và danh sách đoạn phải nạp lại theo chỉ mục mới
    progress.empty()

    st.session_state.notice = (
        f"Đã xử lý {len(files)} file, {len(pages)} trang, {len(chunks)} đoạn "
        f"(mới hoặc cập nhật {stats['added']}, giữ nguyên {stats['kept']}, xoá {stats['removed']})."
    )
    if failed:
        st.session_state.notice += " Không đọc được: " + "; ".join(failed)


def page_count(data: bytes) -> int:
    import pymupdf
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return len(doc)


def save_uploads(uploads: list) -> str | None:
    """Lưu file tải lên vào thư mục làm việc. Trả về thông báo lỗi nếu vượt giới hạn demo."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DEMO:
        if len(uploads) > DEMO_LIMITS["files"]:
            return f"Bản demo nhận tối đa {DEMO_LIMITS['files']} file mỗi lần."
        pages = sum(page_count(f.read_bytes()) for f in DATA_DIR.glob("*.pdf"))
        for upload in uploads:
            if upload.size > DEMO_LIMITS["megabytes"] * 1024 * 1024:
                return f"{upload.name} lớn hơn {DEMO_LIMITS['megabytes']} MB."
            try:
                pages += page_count(upload.getvalue())
            except Exception:
                return f"Không mở được {upload.name}, file có thể bị hỏng."
        if pages > DEMO_LIMITS["pages"]:
            return f"Tổng số trang vượt {DEMO_LIMITS['pages']} trang của bản demo. Hãy xoá bớt tài liệu."
    for upload in uploads:
        (DATA_DIR / safe_name(upload.name)).write_bytes(upload.getbuffer())
    return None


def load_sample() -> None:
    """Bản demo: phiên mới được nạp sẵn tài liệu mẫu để người xem hỏi thử ngay."""
    if not DEMO or st.session_state.get("sample_loaded"):
        return
    st.session_state.sample_loaded = True
    for sample in SAMPLE_DIR.glob("*.pdf"):
        shutil.copy(sample, DATA_DIR / sample.name)
    with st.spinner("Đang chuẩn bị tài liệu mẫu (lần đầu mất khoảng một phút để tải mô hình)..."):
        process_documents()


def sidebar() -> tuple[set[str] | None, int, bool]:
    st.sidebar.header("📂 Tài liệu")
    if DEMO:
        st.sidebar.caption(f"Bản demo: tối đa {DEMO_LIMITS['files']} file, {DEMO_LIMITS['megabytes']} MB mỗi file, "
                           f"{DEMO_LIMITS['pages']} trang mỗi phiên. Tài liệu chỉ lưu tạm trong phiên của bạn.")
    uploads = st.sidebar.file_uploader("Tải PDF lên", type="pdf", accept_multiple_files=True)
    if st.sidebar.button("Xử lý tài liệu", type="primary", use_container_width=True):
        problem = save_uploads(uploads or [])
        if problem:
            st.sidebar.error(problem)
        else:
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
                                   help="Kiểm tra từng ý với tài liệu bằng mô hình NLI (chạy cục bộ, không gọi API)")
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
    if DEMO:
        st.info(f"**Bản demo.** Đã nạp sẵn một tài liệu mẫu; bạn có thể hỏi ngay hoặc tải PDF của mình lên "
                f"(thanh bên trái). Bản demo tắt bước rerank để vừa tài nguyên miễn phí. "
                f"Mã nguồn và kết quả đánh giá: [GitHub]({REPO_URL})")
        load_sample()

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

    if not st.session_state.messages and indexed_documents():
        st.markdown("**Gợi ý câu hỏi:** GDP được tính theo cách tiếp cận chi tiêu thế nào? · "
                    "Năm nào Quốc gia A tăng trưởng cao nhất? · Lãi suất điều hành của Việt Nam là bao nhiêu?"
                    if DEMO else "Hãy đặt câu hỏi về tài liệu đã nạp.")

    blocked = quota_message()
    if blocked:
        st.warning(blocked)
    question = st.chat_input("Đặt câu hỏi về tài liệu...", disabled=bool(blocked) or not indexed_documents())
    if not question:
        return
    count_question()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        with st.spinner("Đang tìm tài liệu và soạn câu trả lời..."):
            try:
                result = ask(question, k=k, with_trust=with_trust, sources=sources,
                             persist_dir=INDEX_DIR, rerank=not DEMO)
            except QuotaExhausted as error:
                result = {"error": f"Hết lượt gọi LLM: {error}"}
            except Exception as error:
                result = {"error": f"Có lỗi khi trả lời: {error}"}
        result["seconds"] = time.perf_counter() - start
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
    if quota_message():
        st.rerun()  # vẽ lại để khoá ô nhập và hiện thông báo hết lượt


main()
