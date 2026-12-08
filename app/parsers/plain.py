from app.parsers.base import (
    ParagraphBlock,
    ParseContext,
    ParsedDocument,
    SourceLocator,
    clean_text,
    make_block_id,
)


def _parse_text(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030", errors="replace")
    return clean_text(text)


class TextParser:
    suffixes = frozenset({".txt", ".md"})
    capabilities = frozenset({"text"})

    def sniff(self, data: bytes) -> bool:
        return False

    def parse(self, data: bytes, ctx: ParseContext) -> ParsedDocument:
        text = _parse_text(data)
        source = SourceLocator(
            format="text",
            line_start=1,
            line_end=text.count("\n") + 1,
        )
        block = ParagraphBlock(
            block_id=make_block_id("", source, "paragraph", text),
            ordinal=0,
            parent_id=None,
            section_path=(),
            source=source,
            text=text,
        )
        return ParsedDocument(blocks=[block])
