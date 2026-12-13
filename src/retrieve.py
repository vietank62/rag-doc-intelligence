"""Tìm kiếm: hybrid (vector + BM25) và rerank."""


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Trả về k đoạn liên quan nhất."""
    raise NotImplementedError
