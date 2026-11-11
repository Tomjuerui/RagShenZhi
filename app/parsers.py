from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from docx import Document as DocxDocument


class DocumentParseError(Exception):
    pass


def _clean_text(text: str) -> str:
    cleaned = text.replace("\x00", "").strip()
    if not cleaned:
        raise DocumentParseError("未提取到文本")
    return cleaned


def _parse_text(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030", errors="replace")
    return _clean_text(text)


def _parse_pdf(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise DocumentParseError("不是有效的 PDF 文件")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise DocumentParseError("PDF 已加密，无法解析")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError("PDF 解析失败") from exc
    return _clean_text(text)


def _parse_docx(data: bytes) -> str:
    if not data.startswith(b"PK\x03\x04"):
        raise DocumentParseError("不是有效的 DOCX 文件")
    try:
        document = DocxDocument(BytesIO(data))
        parts = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append("\t".join(cells))
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError("DOCX 解析失败") from exc
    return _clean_text("\n".join(parts))


_PARSERS = {
    ".txt": _parse_text,
    ".md": _parse_text,
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
}


def parse_document(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    parser = _PARSERS.get(suffix)
    if parser is None:
        raise DocumentParseError(f"不支持的文件类型：{suffix or '无扩展名'}")
    return parser(data)
