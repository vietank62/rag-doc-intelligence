"""Tạo embedding và lưu vào ChromaDB, cập nhật tăng dần.

Chạy:  python -m src.index data
       python -m src.index data --model BAAI/bge-m3   (đổi mô hình sẽ tạo lại chỉ mục)

Chỉ đoạn mới hoặc đã đổi nội dung mới được embedding lại; đoạn của PDF đã xoá
sẽ bị xoá khỏi chỉ mục. Thêm PDF vào data/ rồi chạy lại là đủ.
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import chromadb

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
PERSIST_DIR = "chroma_db"
COLLECTION = "documents"

# Một số mô hình cần tiền tố khác nhau cho câu hỏi và đoạn văn
PREFIXES = {
    "intfloat/multilingual-e5": ("query: ", "passage: "),
}


def prefixes(model_name: str) -> tuple[str, str]:
    for key, value in PREFIXES.items():
        if model_name.startswith(key):
            return value
    return "", ""


@lru_cache(maxsize=2)
def load_model(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed(texts: list[str], model_name: str, is_query: bool = False) -> list[list[float]]:
    """Embedding đã chuẩn hoá độ dài, nên cosine = tích vô hướng."""
    prefix = prefixes(model_name)[0 if is_query else 1]
    vectors = load_model(model_name).encode(
        [prefix + text for text in texts],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 64,
    )
    return vectors.tolist()


def get_collection(persist_dir: str = PERSIST_DIR, model_name: str = DEFAULT_MODEL, reset: bool = False):
    """Mở collection; tạo lại nếu mô hình khác với lúc tạo chỉ mục."""
    client = chromadb.PersistentClient(path=persist_dir)
    existing = {c.name for c in client.list_collections()}
    if COLLECTION in existing:
        collection = client.get_collection(COLLECTION)
        if reset or collection.metadata.get("model") != model_name:
            print(f"Mô hình thay đổi ({collection.metadata.get('model')} -> {model_name}), tạo lại chỉ mục")
            client.delete_collection(COLLECTION)
        else:
            return collection
    return client.create_collection(
        COLLECTION,
        metadata={"model": model_name, "hnsw:space": "cosine"},
        embedding_function=None,  # tự embedding, không để Chroma tải mô hình riêng
    )


def fingerprint(chunk: dict) -> str:
    return hashlib.sha1(chunk["embed_text"].encode("utf-8")).hexdigest()


def build_index(chunks: list[dict], persist_dir: str = PERSIST_DIR,
                model_name: str = DEFAULT_MODEL, reset: bool = False) -> dict:
    """Đồng bộ chỉ mục với danh sách đoạn. Trả về số đoạn thêm, giữ nguyên, xoá."""
    collection = get_collection(persist_dir, model_name, reset)

    stored = collection.get(include=["metadatas"])
    old = {i: m.get("hash") for i, m in zip(stored["ids"], stored["metadatas"])}
    new = {c["id"]: c for c in chunks}

    removed = [i for i in old if i not in new]
    changed = [c for i, c in new.items() if old.get(i) != fingerprint(c)]

    if removed:
        collection.delete(ids=removed)
    for start in range(0, len(changed), 256):
        batch = changed[start:start + 256]
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embed([c["embed_text"] for c in batch], model_name),
            documents=[c["text"] for c in batch],
            metadatas=[{
                "source": c["source"],
                "page": c["page"],
                "page_end": c["page_end"],
                "heading": c["heading"],
                "embed_text": c["embed_text"],
                "hash": fingerprint(c),
            } for c in batch],
        )
    return {"added": len(changed), "kept": len(new) - len(changed), "removed": len(removed)}


def load_chunks(folder: Path) -> list[dict]:
    """Đọc và chia đoạn mọi PDF trong thư mục, lưu kèm chunks.jsonl để xem lại."""
    from .chunk import chunk_pages
    from .parse import parse_pdf

    pages = []
    for file in sorted(folder.glob("*.pdf")):
        try:
            pages += parse_pdf(file)
        except Exception as error:
            print(f"[lỗi] {file.name}: {error}")
    chunks = chunk_pages(pages)
    with (folder / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo chỉ mục vector cho PDF")
    parser.add_argument("folder", nargs="?", default="data")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--persist-dir", default=PERSIST_DIR)
    parser.add_argument("--reset", action="store_true", help="xoá và tạo lại toàn bộ chỉ mục")
    args = parser.parse_args()

    chunks = load_chunks(Path(args.folder))
    if not chunks:
        raise SystemExit(f"Không có đoạn nào từ {args.folder}")
    stats = build_index(chunks, args.persist_dir, args.model, args.reset)
    print(f"{len(chunks)} đoạn: thêm/cập nhật {stats['added']}, giữ nguyên {stats['kept']}, "
          f"xoá {stats['removed']} -> {args.persist_dir}/")


if __name__ == "__main__":
    main()
