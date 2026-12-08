from datetime import datetime
from typing import Literal

from pgvector.sqlalchemy import Vector
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from sqlalchemy import (
    REAL,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base

EMBEDDING_DIM = 512


class KB(Base):
    __tablename__ = "kb"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    strict: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("500"))
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("50"))
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))
    min_score: Mapped[float] = mapped_column(REAL, nullable=False, server_default=text("0.6"))
    max_hops: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("3"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Document(Base):
    __tablename__ = "document"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kb_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("kb.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_format: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_sha256: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    storage_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    parser_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    parser_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    parse_version: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    active_index_version: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    pipeline_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'UPLOADED'")
    )
    pipeline_stage: Mapped[str | None] = mapped_column(Text, nullable=True)
    stage_progress: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    stage_attempts: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    stage_errors: Mapped[list[object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    warnings: Mapped[list[object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    embed_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'pending'")
    )
    graph_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'pending'")
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Chunk(Base):
    __tablename__ = "chunk"
    __table_args__ = (
        Index("chunk_kb_idx", "kb_id"),
        Index("chunk_doc_idx", "doc_id"),
        Index(
            "chunk_embedding_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    doc_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("document.id", ondelete="CASCADE"), nullable=False
    )
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    uid: Mapped[str | None] = mapped_column(Text, nullable=True)
    index_version: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    meta: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentAsset(Base):
    __tablename__ = "document_asset"
    __table_args__ = (
        Index("asset_doc_idx", "doc_id", "kind"),
        Index("asset_sha_idx", "sha256"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    doc_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("document.id", ondelete="CASCADE"), nullable=False
    )
    parse_version: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    figure_no: Mapped[str | None] = mapped_column(Text, nullable=True)
    table_no: Mapped[str | None] = mapped_column(Text, nullable=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    width_cm: Mapped[float | None] = mapped_column(REAL, nullable=True)
    height_cm: Mapped[float | None] = mapped_column(REAL, nullable=True)
    page_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bbox: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    sheet_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    cell_range: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_class: Mapped[str | None] = mapped_column(Text, nullable=True)
    class_confidence: Mapped[float | None] = mapped_column(REAL, nullable=True)
    classifier: Mapped[str | None] = mapped_column(Text, nullable=True)
    classifier_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    ocr_raw: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    ocr_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    ocr_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    vlm_raw: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    vlm_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_card: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    field_provenance: Mapped[dict[str, object] | None] = mapped_column(
        JSONB, nullable=True
    )
    conflicts: Mapped[list[object] | None] = mapped_column(JSONB, nullable=True)
    confidence: Mapped[float | None] = mapped_column(REAL, nullable=True)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'stored'")
    )
    review_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'auto'")
    )
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Conversation(Base):
    __tablename__ = "conversation"
    __table_args__ = (Index("conversation_user_idx", "user_id", desc("updated_at")),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)
    kb_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("kb.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Message(Base):
    __tablename__ = "message"
    __table_args__ = (
        CheckConstraint("role IN ('user','assistant')", name="message_role_check"),
        Index("message_conv_idx", "conversation_id", "id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversation.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'done'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Memory(Base):
    __tablename__ = "memory"
    __table_args__ = (
        UniqueConstraint("user_id", "content_hash", name="memory_user_id_content_hash_key"),
        Index("memory_user_idx", "user_id", "status", "type"),
        Index(
            "memory_embedding_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'fact'"))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, server_default=text("3")
    )
    source_message_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("message.id", ondelete="SET NULL"), nullable=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    event_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RetrievalRef(Base):
    __tablename__ = "retrieval_ref"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('vector','graph','memory')",
            name="retrieval_ref_source_type_check",
        ),
        Index("ref_message_idx", "message_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    message_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("message.id", ondelete="CASCADE"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    ref_id: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float | None] = mapped_column(REAL, nullable=True)
    meta: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class KBCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    strict: bool = False
    chunk_size: int = Field(default=500, ge=1)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=5, ge=1)
    min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    max_hops: int = Field(default=3, ge=1, le=3)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value

    @model_validator(mode="after")
    def _check_overlap(self) -> "KBCreate":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self


class KBOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    strict: bool
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float
    max_hops: int
    created_at: datetime
    document_count: int = 0
    active_count: int = 0
    failed_count: int = 0

    @field_serializer("min_score")
    def _serialize_min_score(self, value: float) -> float:
        return round(value, 3)


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    title: str
    embed_status: str
    graph_status: str
    error: str | None
    retry_count: int
    source_format: str | None = None
    parse_version: int = 1
    active_index_version: int = 0
    pipeline_status: str = "UPLOADED"
    pipeline_stage: str | None = None
    warnings: list[object] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class IndexTriggerIn(BaseModel):
    types: list[Literal["vector", "graph"]] = Field(default_factory=lambda: ["vector"])
    force: bool = False

    @field_validator("types")
    @classmethod
    def _dedupe_types(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("types must not be empty")
        return list(dict.fromkeys(value))  # 去重且保留顺序


class IndexTriggerOut(BaseModel):
    doc_id: int
    scheduled: bool
    embed_status: str
    graph_status: str
    message: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    strict: bool | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class SearchHitOut(BaseModel):
    chunk_id: int
    doc_id: int
    title: str
    content: str
    token_count: int
    score: float


class SearchOut(BaseModel):
    query: str
    kb_id: int
    top_k: int
    min_score: float
    strict: bool
    has_evidence: bool
    max_score: float | None
    refusal: str | None
    hits: list[SearchHitOut]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ChunkOut(BaseModel):
    chunk_id: int
    content: str
    token_count: int
    hit_count: int
    kind: str = "text"
    section_path: list[str] = Field(default_factory=list)
    table_no: str | None = None
    figure_no: str | None = None
    asset_id: int | None = None
    asset_url: str | None = None
    meta: dict[str, object] = Field(default_factory=dict)


class ChunkPageOut(BaseModel):
    items: list[ChunkOut]
    total: int
    page: int
    size: int


class DocumentProgressOut(BaseModel):
    doc_id: int
    pipeline_status: str
    pipeline_stage: str | None
    active_index_version: int
    progress: dict[str, object] = Field(default_factory=dict)
    counts: dict[str, object] = Field(default_factory=dict)
    warnings: list[object] = Field(default_factory=list)
    error: str | None = None


class DocumentAssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    doc_id: int
    kind: str
    figure_no: str | None
    table_no: str | None
    caption: str | None
    content_type: str
    sha256: str
    status: str
    review_status: str = "auto"
    final_card: dict[str, object] | None = None
    asset_url: str | None = None


class AssetReviewIn(BaseModel):
    review_status: str = Field(pattern="^(auto|needs_review|reviewed|rejected)$")
    review_note: str | None = Field(default=None, max_length=2000)


class GraphVertexOut(BaseModel):
    id: str
    name: str
    type: str
    description: str
    chunk_ids: list[int]


class GraphEdgeOut(BaseModel):
    id: str
    source: str
    target: str
    description: str
    weight: int
    chunk_ids: list[int]


class GraphViewOut(BaseModel):
    doc_id: int
    vertices: list[GraphVertexOut]
    edges: list[GraphEdgeOut]
    truncated: bool
    vertex_total: int
    edge_total: int


class ConversationCreate(BaseModel):
    kb_id: int | None = Field(default=None, ge=1)
    title: str | None = Field(default=None, max_length=200)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int | None
    title: str | None
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    token_count: int
    status: str
    created_at: datetime


class MessagePageOut(BaseModel):
    items: list[MessageOut]
    limit: int
    has_more: bool
    next_before: int | None


class RetrievalRefOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_type: str
    ref_id: str
    score: float | None
    meta: dict[str, object]
    created_at: datetime


class RetrievalRefsOut(BaseModel):
    message_id: int
    total: int
    items: list[RetrievalRefOut]


class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    content: str
    importance: int
    status: str
    source_message_id: int | None
    created_at: datetime
    updated_at: datetime


class MemoryPageOut(BaseModel):
    items: list[MemoryOut]
    total: int
    page: int
    size: int


class MemoryClearIn(BaseModel):
    confirm: str = Field(min_length=1, max_length=20)


class MemoryClearOut(BaseModel):
    deleted: int
