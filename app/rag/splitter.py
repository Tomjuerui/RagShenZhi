from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from transformers import AutoTokenizer

from app.config import get_settings

SEPARATORS = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
    "，",
    ",",
    "、",
    " ",
    "",
)


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def split(self, text: str, max_tokens: int) -> list[str]: ...

    def tail(self, text: str, token_count: int) -> str: ...


class BgeTokenCounter:
    def __init__(self, model_name: str) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._tokenizer.model_max_length = 10**12

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def _offsets(self, text: str) -> list[tuple[int, int]]:
        encoding = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        return encoding["offset_mapping"]

    def split(self, text: str, max_tokens: int) -> list[str]:
        # BERT 系中文 tokenizer 的 decode 会在汉字之间补空格，按字符偏移切原文才不丢格式
        offsets = self._offsets(text)
        pieces: list[str] = []
        for start in range(0, len(offsets), max_tokens):
            end = min(start + max_tokens, len(offsets))
            pieces.append(text[offsets[start][0] : offsets[end - 1][1]])
        return pieces

    def tail(self, text: str, token_count: int) -> str:
        if token_count <= 0:
            return ""
        offsets = self._offsets(text)
        if len(offsets) <= token_count:
            return text
        return text[offsets[-token_count][0] :]


@lru_cache(maxsize=1)
def get_default_token_counter() -> BgeTokenCounter:
    return BgeTokenCounter(get_settings().embedding_model)


@dataclass(frozen=True)
class SplitPiece:
    content: str
    token_count: int


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    counter: TokenCounter | None = None,
) -> list[SplitPiece]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    if not text or not text.strip():
        return []

    actual = counter or get_default_token_counter()
    segments = _split_segments(text, chunk_size, actual, 0)
    chunks = _pack(segments, chunk_size, chunk_overlap, actual)
    return [
        SplitPiece(content=chunk, token_count=actual.count(chunk))
        for chunk in chunks
        if chunk.strip()
    ]


def _split_keep(text: str, separator: str) -> list[str]:
    parts = text.split(separator)
    segments: list[str] = []
    last_index = len(parts) - 1
    for index, part in enumerate(parts):
        segment = part if index == last_index else part + separator
        if segment:
            segments.append(segment)
    return segments


def _split_segments(
    text: str,
    chunk_size: int,
    counter: TokenCounter,
    separator_index: int,
) -> list[str]:
    if counter.count(text) <= chunk_size:
        return [text]
    if separator_index >= len(SEPARATORS) or SEPARATORS[separator_index] == "":
        return counter.split(text, chunk_size)

    segments = _split_keep(text, SEPARATORS[separator_index])
    if len(segments) <= 1:
        return _split_segments(text, chunk_size, counter, separator_index + 1)

    pieces: list[str] = []
    for segment in segments:
        if counter.count(segment) <= chunk_size:
            pieces.append(segment)
        else:
            pieces.extend(
                _split_segments(segment, chunk_size, counter, separator_index + 1)
            )
    return pieces


def _pack(
    segments: list[str],
    chunk_size: int,
    chunk_overlap: int,
    counter: TokenCounter,
) -> list[str]:
    chunks: list[str] = []
    current = ""
    current_count = 0

    for segment in segments:
        segment_count = counter.count(segment)
        if current and current_count + segment_count > chunk_size:
            chunks.append(current)
            overlap_text = counter.tail(current, chunk_overlap) if chunk_overlap else ""
            if overlap_text and counter.count(overlap_text + segment) <= chunk_size:
                current = overlap_text + segment
                current_count = counter.count(current)
            else:
                current = segment
                current_count = segment_count
        else:
            current += segment
            current_count += segment_count

        if current_count > chunk_size:
            pieces = counter.split(current, chunk_size)
            chunks.extend(pieces[:-1])
            current = pieces[-1]
            current_count = counter.count(current)

    if current:
        chunks.append(current)
    return chunks
