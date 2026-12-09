import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import DocumentAsset
from app.storage import AssetStorage, get_asset_storage

logger = logging.getLogger("app.enrichment")

FIGURE_PROMPT_VERSION = "figure-card-v1"
STRUCTURAL_LABELS = {
    "chart",
    "diagram",
    "flowchart",
    "org_chart",
    "network",
    "timeline",
    "photo",
    "ui",
    "complex_table",
}
_STRUCTURAL_KEYWORDS = (
    "组织架构",
    "流程",
    "关系",
    "网络",
    "时间轴",
    "曲线",
    "柱状",
    "气泡",
    "瀑布",
    "分布",
    "架构",
)
_TEXT_KEYWORDS = ("扫描", "截图", "文字", "文本")
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")


@dataclass(frozen=True)
class ImageClass:
    label: str
    confidence: float
    method: str


@dataclass(frozen=True)
class OcrResult:
    text: str
    mean_conf: float = 0.0
    p10_conf: float = 0.0
    char_count: int = 0
    numeric_validity: float = 0.0
    structure_score: float = 0.0
    ok: bool = False

    def quality_ok(self) -> bool:
        return (
            self.ok
            and self.mean_conf >= 0.90
            and self.p10_conf >= 0.75
            and self.char_count >= 20
            and self.numeric_validity >= 0.95
            and self.structure_score < 0.30
        )


class ImageClassifier(Protocol):
    def classify(self, image: bytes, caption: str, context: str) -> ImageClass: ...


class OcrClient(Protocol):
    def recognize(self, image: bytes) -> OcrResult: ...


class VlmClient(Protocol):
    def card(self, image: bytes, caption: str, context: str) -> dict: ...


class HeuristicImageClassifier:
    def classify(self, image: bytes, caption: str, context: str) -> ImageClass:
        text = f"{caption} {context}"
        for keyword in _STRUCTURAL_KEYWORDS:
            if keyword in text:
                return ImageClass("chart", 0.75, "caption_keyword")
        for keyword in _TEXT_KEYWORDS:
            if keyword in text:
                return ImageClass("text_scan", 0.65, "caption_keyword")
        return ImageClass("unknown", 0.3, "fallback")


class NoopOcrClient:
    def recognize(self, image: bytes) -> OcrResult:
        return OcrResult(text="", ok=False)


class NoopVlmClient:
    def card(self, image: bytes, caption: str, context: str) -> dict:
        raise RuntimeError("VLM 未配置")


class OpenAiCompatibleVlmClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60):
        from openai import OpenAI

        if not model:
            raise RuntimeError("VLM 模型未配置")
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self._model = model

    def card(self, image: bytes, caption: str, context: str) -> dict:
        encoded = base64.b64encode(image).decode("ascii")
        if image.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif image.startswith(b"\xff\xd8"):
            mime = "image/jpeg"
        else:
            mime = "image/png"
        prompt = (
            "你是文档图表转写器。只根据图片中可见内容输出 JSON，不要推断或补全。\n"
            f"图片标题：{caption}\n图前说明：{context}\n"
            "输出：figure_type/title/summary/data_rows/relation_rows/uncertain。\n"
            "data_rows 每行形如 'L1：设计产能=6.0 GWh；利用率=78%'；"
            "relation_rows 形如 'A（角色）--关系-->B（角色）'。"
        )
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        },
                    ],
                }
            ],
        )
        content = response.choices[0].message.content or ""
        return parse_json_object(content)


def parse_json_object(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(data, dict):
        raise ValueError("JSON root must be an object")
    return data


def route_image(
    image_class: ImageClass,
    ocr: OcrResult | None,
    *,
    need_relations: bool = False,
) -> str:
    """返回 skip/ocr/vlm；结构图先于 OCR 质量判断。"""
    if image_class.label in STRUCTURAL_LABELS or need_relations:
        return "vlm"
    if image_class.label == "unknown":
        return "vlm"
    if image_class.label == "text_scan" and ocr is not None and ocr.quality_ok():
        return "ocr"
    return "vlm"


def _ocr_card(ocr: OcrResult, caption: str) -> dict:
    lines = [line.strip() for line in ocr.text.splitlines() if line.strip()]
    return {
        "figure_type": "text_scan",
        "title": caption,
        "summary": caption,
        "data_rows": lines,
        "relation_rows": [],
        "uncertain": [] if ocr.quality_ok() else ["OCR 质量未达阈值"],
    }


def _card_numbers(card: dict) -> set[str]:
    numbers: set[str] = set()
    for row in card.get("data_rows", []) + card.get("relation_rows", []):
        numbers.update(_NUMBER_RE.findall(str(row)))
    return numbers


def _as_text_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def merge_card_with_ocr(card: dict, ocr: OcrResult | None) -> tuple[dict, list[str]]:
    conflicts: list[str] = []
    if ocr is None or not ocr.text:
        return card, conflicts
    ocr_numbers = set(_NUMBER_RE.findall(ocr.text))
    missing = [number for number in _card_numbers(card) if number not in ocr_numbers]
    if missing:
        conflicts.extend(missing)
        card["uncertain"] = _as_text_list(card.get("uncertain")) + missing
    return card, conflicts


def render_figure_card(card: dict | None, figure_no: str | None) -> str:
    if not card:
        return ""
    prefix = figure_no or "图"
    lines: list[str] = []
    if card.get("summary"):
        lines.append(f"图意：{card['summary']}")
    for row in card.get("data_rows", []):
        lines.append(f"{prefix}｜{row}")
    for row in card.get("relation_rows", []):
        lines.append(f"{prefix}｜{row}")
    uncertain = _as_text_list(card.get("uncertain"))
    if uncertain:
        lines.append("不确定项：" + "；".join(uncertain))
    return "\n".join(lines)


def _context_for_asset(asset: DocumentAsset) -> str:
    return asset.caption or ""


def enrich_document_figures(
    session: Session,
    doc_id: int,
    *,
    storage: AssetStorage | None = None,
    classifier: ImageClassifier | None = None,
    ocr: OcrClient | None = None,
    vlm: VlmClient | None = None,
    force: bool = False,
) -> dict:
    store = storage or get_asset_storage()
    classifier = classifier or HeuristicImageClassifier()
    ocr = ocr or NoopOcrClient()
    assets = list(
        session.scalars(
            select(DocumentAsset).where(
                DocumentAsset.doc_id == doc_id,
                DocumentAsset.kind == "image",
            )
        )
    )
    counts = {"total": len(assets), "done": 0, "skipped": 0, "failed": 0}
    for asset in assets:
        if not force and asset.status == "done" and asset.final_card:
            counts["done"] += 1
            continue
        try:
            image = store.get(asset.storage_key)
            context = _context_for_asset(asset)
            image_class = classifier.classify(image, asset.caption or "", context)
            ocr_result = ocr.recognize(image)
            route = route_image(image_class, ocr_result)
            card: dict | None = None
            conflicts: list[str] = []
            if route == "vlm":
                if vlm is None:
                    asset.status = "skipped"
                    asset.error = "VLM 未配置"
                    counts["skipped"] += 1
                    continue
                card = vlm.card(image, asset.caption or "", context)
                card, conflicts = merge_card_with_ocr(card, ocr_result)
            elif route == "ocr":
                card = _ocr_card(ocr_result, asset.caption or "")
            else:
                counts["skipped"] += 1
                continue
            asset.image_class = image_class.label
            asset.class_confidence = image_class.confidence
            asset.classifier = image_class.method
            asset.classifier_version = "heuristic-v1"
            asset.ocr_raw = {
                "text": ocr_result.text,
                "mean_conf": ocr_result.mean_conf,
                "p10_conf": ocr_result.p10_conf,
                "char_count": ocr_result.char_count,
                "numeric_validity": ocr_result.numeric_validity,
                "structure_score": ocr_result.structure_score,
            }
            asset.vlm_raw = card if route == "vlm" else None
            asset.final_card = card
            asset.field_provenance = {
                "source": "vlm" if route == "vlm" else "ocr",
                "conflicts": conflicts,
            }
            asset.conflicts = conflicts
            asset.confidence = image_class.confidence
            asset.status = "done"
            asset.review_status = "needs_review" if conflicts else "auto"
            counts["done"] += 1
        except Exception as exc:
            asset.status = "failed"
            asset.error = str(exc)[:1000]
            asset.review_status = "needs_review"
            counts["failed"] += 1
            logger.warning(
                "asset_enrich_failed",
                extra={"doc_id": doc_id, "asset_id": asset.id, "error": str(exc)},
            )
    session.commit()
    return counts


def get_vlm_client_from_settings() -> VlmClient | None:
    settings = get_settings()
    model = getattr(settings, "vlm_model", "")
    if not model:
        return None
    return OpenAiCompatibleVlmClient(
        base_url=getattr(settings, "vlm_base_url", settings.llm_base_url),
        api_key=getattr(settings, "vlm_api_key", settings.llm_api_key).get_secret_value(),
        model=model,
        timeout=getattr(settings, "vlm_timeout", 60),
    )
