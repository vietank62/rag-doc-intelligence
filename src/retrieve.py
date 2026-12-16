"""Tìm kiếm hybrid: vector (ChromaDB) + từ khoá (BM25), gộp bằng RRF, rồi rerank.

Chạy thử:  python -m src.retrieve "GDP khác GNP thế nào?"
           python -m src.retrieve "lạm phát là gì" --mode vector --no-rerank
"""

import argparse
import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .index import DEFAULT_MODEL, PERSIST_DIR, embed, get_collection

DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # đa ngôn ngữ, nhẹ
RRF_K = 60  # hằng số chuẩn của Reciprocal Rank Fusion


def tokenize(text: str) -> list[str]:
    """Tách từ cho BM25. Tiếng Việt viết tách âm tiết, nên thêm cặp âm tiết liền
    nhau ("kinh_tế", "lạm_phát") để khớp được từ ghép."""
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class Retriever:
    def __init__(self, persist_dir: str = PERSIST_DIR, model_name: str = DEFAULT_MODEL,
                 reranker: str | None = DEFAULT_RERANKER):
        self.model_name = model_name
        self.reranker_name = reranker
        self.collection = get_collection(persist_dir, model_name)
        data = self.collection.get(include=["documents", "metadatas"])
        self.chunks = {
            chunk_id: {"id": chunk_id, "text": doc, **meta}
            for chunk_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        }
        if not self.chunks:
            raise RuntimeError("Chỉ mục trống, hãy chạy: python -m src.index data")
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["embed_text"]) for i in self.ids])

    def allowed(self, sources: set[str] | None) -> list[int]:
        return [i for i, chunk_id in enumerate(self.ids)
                if not sources or self.chunks[chunk_id]["source"] in sources]

    def vector_search(self, query: str, n: int, sources: set[str] | None = None) -> list[str]:
        count = len(self.allowed(sources))
        if not count:
            return []
        result = self.collection.query(
            query_embeddings=embed([query], self.model_name, is_query=True),
            n_results=min(n, count),
            where={"source": {"$in": sorted(sources)}} if sources else None,
        )
        return result["ids"][0]

    def keyword_search(self, query: str, n: int, sources: set[str] | None = None) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(self.allowed(sources), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in ranked[:n] if scores[i] > 0]

    @staticmethod
    def fuse(*rankings: list[str]) -> list[tuple[str, float]]:
        """RRF: cộng 1/(k + hạng) từ mỗi danh sách. Không cần chuẩn hoá điểm
        giữa hai cách tìm vốn có thang điểm rất khác nhau."""
        scores = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        model = load_reranker(self.reranker_name)
        scores = model.predict([(query, c["text"]) for c in candidates])
        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = True,
                 candidates: int = 30, sources: set[str] | None = None) -> list[dict]:
        """mode: 'vector', 'bm25' hoặc 'hybrid'; sources: chỉ tìm trong các file này.
        Trả về k đoạn, kèm điểm."""
        sources = set(sources) if sources else None
        rankings = []
        if mode in ("vector", "hybrid"):
            rankings.append(self.vector_search(query, candidates, sources))
        if mode in ("bm25", "hybrid"):
            rankings.append(self.keyword_search(query, candidates, sources))

        fused = self.fuse(*rankings)[:candidates]
        results = [{**self.chunks[i], "score": score} for i, score in fused]
        if rerank and self.reranker_name and results:
            results = self.rerank(query, results)
        return results[:k]


@lru_cache(maxsize=1)
def load_reranker(model_name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


@lru_cache(maxsize=4)
def get_retriever(persist_dir: str = PERSIST_DIR, model_name: str = DEFAULT_MODEL) -> Retriever:
    return Retriever(persist_dir, model_name)


def retrieve(query: str, k: int = 5, persist_dir: str = PERSIST_DIR, **options) -> list[dict]:
    """Trả về k đoạn liên quan nhất trong chỉ mục ở persist_dir."""
    return get_retriever(persist_dir).retrieve(query, k, **options)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tìm đoạn liên quan đến câu hỏi")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    for rank, chunk in enumerate(retrieve(args.query, args.k, mode=args.mode,
                                          rerank=not args.no_rerank), start=1):
        pages = chunk["page"] if chunk["page"] == chunk["page_end"] else f"{chunk['page']}-{chunk['page_end']}"
        score = chunk.get("rerank_score", chunk["score"])
        preview = " ".join(chunk["text"].split())[:160]
        print(f"{rank}. [{chunk['source']} tr.{pages}] ({score:.3f}) {chunk['heading']}\n   {preview}\n")


if __name__ == "__main__":
    main()
