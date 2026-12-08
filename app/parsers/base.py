import hashlib
from dataclasses import dataclass, field
from typing import Protocol


class DocumentParseError(Exception):
    pass


def clean_text(text: str) -> str:
    cleaned = text.replace("\x00", "").strip()
    if not cleaned:
        raise DocumentParseError("未提取到文本")
    return cleaned


@dataclass(frozen=True)
class SourceLocator:
    format: str
    block_index: int | None = None
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    sheet: str | None = None
    cell_range: str | None = None
    line_start: int | None = None
    line_end: int | None = None

    def canonical(self) -> str:
        return "|".join(
            "" if value is None else str(value)
            for value in (
                self.format,
                self.block_index,
                self.page,
                self.bbox,
                self.sheet,
                self.cell_range,
                self.line_start,
                self.line_end,
            )
        )


@dataclass(frozen=True)
class Cell:
    value: str
    raw: str | None = None
    formula: bool = False
    merged_range: str | None = None


@dataclass(frozen=True)
class BlockEnvelope:
    block_id: str
    ordinal: int
    parent_id: str | None
    section_path: tuple[str, ...]
    source: SourceLocator
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class HeadingBlock(BlockEnvelope):
    text: str = ""
    level: int = 1
    role: str = "section"


@dataclass(frozen=True)
class ParagraphBlock(BlockEnvelope):
    text: str = ""


@dataclass(frozen=True)
class ListBlock(BlockEnvelope):
    items: list[str] = field(default_factory=list)
    ordered: bool = False


@dataclass(frozen=True)
class TableBlock(BlockEnvelope):
    caption: str = ""
    headers: list[str] = field(default_factory=list)
    rows: list[list[Cell]] = field(default_factory=list)
    table_no: str | None = None


@dataclass(frozen=True)
class FigureBlock(BlockEnvelope):
    caption: str = ""
    asset_id: int | None = None
    figure_no: str | None = None
    figure_type: str | None = None
    card: dict | None = None


@dataclass(frozen=True)
class ParsedAsset:
    figure_no: str
    caption: str
    relative_path: str
    content_type: str
    sha256: str
    data: bytes


@dataclass(frozen=True)
class ParsedDocument:
    blocks: list[BlockEnvelope]
    assets: list[ParsedAsset] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ParseContext:
    asset_store: object | None = None
    limits: dict | None = None
    options: dict | None = None


class DocumentParser(Protocol):
    suffixes: frozenset[str]
    capabilities: frozenset[str]

    def sniff(self, data: bytes) -> bool: ...

    def parse(self, data: bytes, ctx: ParseContext) -> ParsedDocument: ...


def make_block_id(
    document_key: str,
    source: SourceLocator,
    block_type: str,
    content: str,
) -> str:
    content_hash = hashlib.sha1(content.encode("utf-8")).hexdigest()
    payload = f"{document_key}|{source.canonical()}|{block_type}|{content_hash}"
    return "b" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
