"""Đọc PDF thành text/markdown."""

from pathlib import Path


def parse_pdf(path: Path) -> list[dict]:
    """Trả về danh sách trang: {'source', 'page', 'text'}."""
    raise NotImplementedError
