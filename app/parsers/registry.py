from pathlib import Path

from app.parsers.base import (
    DocumentParseError,
    DocumentParser,
    ParseContext,
    ParsedDocument,
)


class ParserRegistry:
    def __init__(self) -> None:
        self._parsers: list[DocumentParser] = []

    def register(self, parser: DocumentParser) -> DocumentParser:
        self._parsers.append(parser)
        return parser

    def resolve(self, filename: str, data: bytes) -> DocumentParser:
        suffix = Path(filename).suffix.lower()
        for parser in self._parsers:
            if suffix in parser.suffixes:
                return parser
        for parser in self._parsers:
            if parser.sniff(data):
                return parser
        raise DocumentParseError(f"不支持的文件类型：{suffix or '无扩展名'}")


_registry: ParserRegistry | None = None


def get_registry() -> ParserRegistry:
    global _registry
    if _registry is None:
        from app.parsers.docx import DocxParser
        from app.parsers.pdf import PdfParser
        from app.parsers.plain import TextParser
        from app.parsers.xlsx import XlsxParser

        _registry = ParserRegistry()
        _registry.register(TextParser())
        _registry.register(PdfParser())
        _registry.register(DocxParser())
        _registry.register(XlsxParser())
    return _registry


def parse_document_with_assets(
    filename: str,
    data: bytes,
    ctx: ParseContext | None = None,
) -> ParsedDocument:
    parser = get_registry().resolve(filename, data)
    return parser.parse(data, ctx or ParseContext())


def parse_document(filename: str, data: bytes) -> str:
    from app.parsers.serialize import serialize

    return serialize(parse_document_with_assets(filename, data))
