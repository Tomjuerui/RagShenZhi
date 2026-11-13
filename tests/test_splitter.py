import pytest

from app.rag.splitter import SplitPiece, split_text


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [text[i : i + max_tokens] for i in range(0, len(text), max_tokens)]

    def tail(self, text: str, token_count: int) -> str:
        return text[-token_count:] if token_count > 0 else ""


COUNTER = CharCounter()


def test_empty_text_returns_no_chunks() -> None:
    assert split_text("", 10, 2, COUNTER) == []
    assert split_text("   \n", 10, 2, COUNTER) == []


def test_short_text_returns_single_chunk() -> None:
    pieces = split_text("你好世界", 10, 2, COUNTER)
    assert len(pieces) == 1
    assert pieces[0] == SplitPiece("你好世界", 4)


def test_chunks_respect_token_limit_and_cover_text() -> None:
    text = "a" * 25
    pieces = split_text(text, 10, 0, COUNTER)
    assert all(piece.token_count <= 10 for piece in pieces)
    assert "".join(piece.content for piece in pieces) == text


def test_no_separator_long_text_is_hard_split() -> None:
    text = "x" * 30
    pieces = split_text(text, 7, 2, COUNTER)
    assert len(pieces) >= 5
    assert all(piece.token_count <= 7 for piece in pieces)
    assert pieces[-1].content.endswith("x")


def test_chinese_sentence_overlap() -> None:
    text = "甲。乙。丙。丁。"
    pieces = split_text(text, 4, 1, COUNTER)
    assert all(piece.token_count <= 4 for piece in pieces)
    assert "甲。" in pieces[0].content
    assert any("乙。" in piece.content for piece in pieces)


def test_overlong_sentence_is_split_by_tokens() -> None:
    text = "啊" * 30 + "。"
    pieces = split_text(text, 8, 2, COUNTER)
    assert all(piece.token_count <= 8 for piece in pieces)
    assert sum(len(piece.content) for piece in pieces) >= 30


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        split_text("abc", 0, 0, COUNTER)
    with pytest.raises(ValueError):
        split_text("abc", 10, 10, COUNTER)
    with pytest.raises(ValueError):
        split_text("abc", 10, -1, COUNTER)
