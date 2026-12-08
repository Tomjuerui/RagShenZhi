import psycopg
import pytest
from pgvector.sqlalchemy import Vector

import app.models  # noqa: F401  注册模型到 Base.metadata
from app.config import get_settings
from app.db import Base
from scripts.migrate import apply_migrations

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {
    "kb",
    "document",
    "chunk",
    "document_asset",
    "conversation",
    "message",
    "memory",
    "retrieval_ref",
}
EXPECTED_INDEXES = {
    "chunk_kb_idx",
    "chunk_doc_idx",
    "chunk_embedding_idx",
    "conversation_user_idx",
    "message_conv_idx",
    "memory_user_idx",
    "memory_embedding_idx",
    "ref_message_idx",
}
EXPECTED_FK_DELETE = {
    "document_kb_id_fkey": "c",
    "chunk_doc_id_fkey": "c",
    "conversation_kb_id_fkey": "n",
    "message_conversation_id_fkey": "c",
    "memory_source_message_id_fkey": "n",
    "retrieval_ref_message_id_fkey": "c",
}


@pytest.fixture(scope="module")
def database_url() -> str:
    url = get_settings().database_url.get_secret_value()
    try:
        with psycopg.connect(url, connect_timeout=3):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL 不可用，先执行 docker compose up -d：{exc}")
    return url


@pytest.fixture(scope="module", autouse=True)
def migrated(database_url: str) -> None:
    apply_migrations(database_url)
    apply_migrations(database_url)


def test_models_metadata_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_models_embedding_dimension() -> None:
    for table_name in ("chunk", "memory"):
        column_type = Base.metadata.tables[table_name].c.embedding.type
        assert isinstance(column_type, Vector)
        assert column_type.dim == 512


def test_migration_is_idempotent(database_url: str) -> None:
    assert apply_migrations(database_url) == []


def test_tables_exist(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    assert EXPECTED_TABLES <= {row[0] for row in rows}


def test_vector_columns_are_512(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            """
            SELECT c.relname, format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND a.attname = 'embedding' AND NOT a.attisdropped
              AND c.relkind = 'r'
            ORDER BY c.relname
            """
        ).fetchall()
    assert dict(rows) == {"chunk": "vector(512)", "memory": "vector(512)"}


def test_indexes_exist(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"
        ).fetchall()
    assert EXPECTED_INDEXES <= {row[0] for row in rows}


def test_hnsw_indexes(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            """
            SELECT indexname, indexdef FROM pg_indexes
            WHERE schemaname = 'public'
              AND indexname IN ('chunk_embedding_idx', 'memory_embedding_idx')
            """
        ).fetchall()
    assert len(rows) == 2
    for _, indexdef in rows:
        assert "USING hnsw" in indexdef
        assert "vector_cosine_ops" in indexdef


def test_constraints(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            """
            SELECT conname, contype, confdeltype
            FROM pg_constraint
            WHERE connamespace = 'public'::regnamespace
            """
        ).fetchall()
    by_name = {row[0]: (row[1], row[2]) for row in rows}
    assert by_name["message_role_check"][0] == "c"
    assert by_name["retrieval_ref_source_type_check"][0] == "c"
    assert "memory_user_id_content_hash_key" in by_name
    for name, action in EXPECTED_FK_DELETE.items():
        assert by_name[name] == ("f", action)
