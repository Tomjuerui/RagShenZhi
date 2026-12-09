import logging
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from time import perf_counter

from sqlalchemy.orm import Session

from app.db import get_session_factory
from app.models import KB
from app.rag.embedder import EmbeddingService, get_embedding_service
from app.rag.graph_search import GRAPH_TIMEOUT, GraphSearchResult, graph_search
from app.rag.llm import LlmClient, LlmError, LlmTimeout, StreamUsage, get_llm_client
from app.rag.splitter import TokenCounter, get_default_token_counter
from app.rag.vector_store import ChunkHit, search_chunks
from app.services.conversations import append_message, get_owned_conversation
from app.services.memory_extract import MemoryJob, should_skip
from app.services.memory_recall import MemoryHit, search_memories
from app.services.prompt import PromptItem, build_answer_prompt
from app.services.query_rewrite import rewrite_query
from app.services.refs import dedupe_refs
from app.services.retrieval import EVIDENCE_MIN_SCORE, STRICT_REFUSAL
from app.services.short_memory import HistoryMessage, load_short_history
from app.workers import submit_memory_job

logger = logging.getLogger("app.ask")

VECTOR_PATH_TIMEOUT = 10.0
MEMORY_PATH_TIMEOUT = 10.0
GRAPH_PATH_TIMEOUT = GRAPH_TIMEOUT + 1.0
ANSWER_MAX_TOKENS = 4096
ANSWER_TEMPERATURE = 0.3
TITLE_MAX_CHARS = 20
GRAPH_REF_LIMIT = 50


@dataclass(frozen=True)
class KbSettings:
    kb_id: int
    strict: bool
    top_k: int
    min_score: float
    max_hops: int


@dataclass(frozen=True)
class AskContext:
    conversation_id: int
    user_id: str
    question: str
    history: tuple[HistoryMessage, ...]  # 追加当前提问之前的历史
    kb: KbSettings | None
    user_message_id: int
    started: float


@dataclass(frozen=True)
class Evidence:
    knowledge: tuple[PromptItem, ...]
    graph: tuple[PromptItem, ...]
    memory: tuple[PromptItem, ...]
    refs: tuple[dict[str, object], ...]
    has_evidence: bool     # 三路任一路命中（决定严格拒答）
    has_knowledge: bool    # 向量/图谱命中（决定 Prompt 是否标注无资料）


EMPTY_EVIDENCE = Evidence((), (), (), (), False, False)


def _open_session() -> Session:
    return get_session_factory()()


def prepare_ask(
    session: Session,
    conversation_id: int,
    user_id: str,
    question: str,
    *,
    counter: TokenCounter | None = None,
) -> AskContext:
    started = perf_counter()
    conversation = get_owned_conversation(session, conversation_id, user_id)
    history = load_short_history(
        session, conversation_id, user_id, counter=counter
    )

    kb = None
    if conversation.kb_id is not None:
        row = session.get(KB, conversation.kb_id)
        if row is not None:
            kb = KbSettings(
                row.id, row.strict, row.top_k, row.min_score, row.max_hops
            )

    actual = counter or get_default_token_counter()
    message = append_message(
        session,
        conversation_id,
        user_id,
        "user",
        question,
        token_count=actual.count(question),
        title_if_empty=question[:TITLE_MAX_CHARS],
    )
    return AskContext(
        conversation_id=conversation_id,
        user_id=user_id,
        question=question,
        history=history.messages,
        kb=kb,
        user_message_id=message.id,
        started=started,
    )


def _vector_channel(
    session_factory: Callable[[], Session],
    kb: KbSettings,
    query_vector: list[float],
) -> list[ChunkHit]:
    session = session_factory()  # 独立会话，避免与生产者线程共享 Session
    try:
        return search_chunks(
            session, kb.kb_id, query_vector, kb.top_k, kb.min_score
        )
    finally:
        session.close()


def _memory_channel(
    session_factory: Callable[[], Session],
    user_id: str,
    query_vector: list[float],
) -> list[MemoryHit]:
    session = session_factory()
    try:
        return search_memories(session, user_id, query_vector)
    finally:
        session.close()


def _future_result(future: Future, timeout: float, stage: str):
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        logger.warning(
            "ask_stage_timeout", extra={"stage": stage, "timeout_s": timeout}
        )
    except Exception:
        logger.warning("ask_stage_failed", extra={"stage": stage}, exc_info=True)
    return None


def _has_knowledge(
    hits: list[ChunkHit], graph_items: tuple[PromptItem, ...]
) -> bool:
    return (
        any(hit.score >= EVIDENCE_MIN_SCORE for hit in hits) or bool(graph_items)
    )


def _memory_items(
    hits: list[MemoryHit],
) -> tuple[tuple[PromptItem, ...], tuple[dict[str, object], ...]]:
    items = tuple(PromptItem(hit.content, hit.score) for hit in hits)
    refs = tuple(
        {
            "source_type": "memory",
            "ref_id": str(hit.id),
            "score": round(hit.score, 3),
            "meta": {
                "content": hit.content,
                "importance": hit.importance,
            },
        }
        for hit in hits
    )
    return items, refs


def collect_evidence(
    kb: KbSettings | None,
    user_id: str,
    query: str,
    *,
    session_factory: Callable[[], Session] = _open_session,
    embedder: EmbeddingService | None = None,
) -> Evidence:
    actual = embedder or get_embedding_service()
    query_vector = None
    try:
        query_vector = actual.embed_query(query)
    except Exception:
        logger.warning("ask_query_embed_failed", exc_info=True)

    pool = ThreadPoolExecutor(max_workers=3)
    vector_future = (
        pool.submit(_vector_channel, session_factory, kb, query_vector)
        if kb is not None and query_vector is not None
        else None
    )
    memory_future = (
        pool.submit(_memory_channel, session_factory, user_id, query_vector)
        if query_vector is not None
        else None
    )
    graph_future = (
        pool.submit(graph_search, query, kb.kb_id, max_hops=kb.max_hops)
        if kb is not None
        else None
    )
    try:
        hits = (
            _future_result(vector_future, VECTOR_PATH_TIMEOUT, "vector")
            if vector_future is not None
            else []
        ) or []
        memories = (
            _future_result(memory_future, MEMORY_PATH_TIMEOUT, "memory")
            if memory_future is not None
            else []
        ) or []
        graph = (
            _future_result(graph_future, GRAPH_PATH_TIMEOUT, "graph")
            if graph_future is not None
            else None
        )
    finally:
        pool.shutdown(wait=False)  # 超时支线不阻塞回答

    knowledge, vector_refs = _knowledge_items(hits)
    graph_items, graph_refs = _graph_items(graph)
    memory_items, memory_refs = _memory_items(memories)
    has_knowledge = _has_knowledge(hits, graph_items)
    return Evidence(
        knowledge=knowledge,
        graph=graph_items,
        memory=memory_items,
        refs=vector_refs + graph_refs + memory_refs,
        has_evidence=has_knowledge or bool(memory_items),
        has_knowledge=has_knowledge,
    )


def _knowledge_items(
    hits: list[ChunkHit],
) -> tuple[tuple[PromptItem, ...], tuple[dict[str, object], ...]]:
    items = tuple(PromptItem(hit.content, hit.score) for hit in hits)
    refs = tuple(
        {
            "source_type": "vector",
            "ref_id": str(hit.chunk_id),
            "score": round(hit.score, 3),
            "meta": {
                "doc_id": hit.doc_id,
                "title": hit.title,
                "chunk_uid": hit.meta.get("uid"),
                "index_version": hit.meta.get("index_version"),
                "kind": hit.meta.get("kind", "text"),
                "section_path": hit.meta.get("section_path", []),
                "table_no": hit.meta.get("table_no"),
                "row_start": hit.meta.get("row_start"),
                "row_end": hit.meta.get("row_end"),
                "figure_no": hit.meta.get("figure_no"),
            },
        }
        for hit in hits
    )
    return items, refs


def _graph_items(
    result: GraphSearchResult | None,
) -> tuple[tuple[PromptItem, ...], tuple[dict[str, object], ...]]:
    if result is None or (not result.entities and not result.relations):
        return (), ()

    names = {entity.key: entity.name for entity in result.entities}
    max_weight = max(
        (relation.weight for relation in result.relations), default=0
    ) or 1
    scored: list[tuple[float, str, dict[str, object]]] = []

    for entity in result.entities:
        score = 1.0 / (1 + entity.hop)
        text = f"实体 {entity.name}（{entity.type}）"
        if entity.description:
            text += f"：{entity.description}"
        scored.append(
            (
                score,
                text,
                {
                    "source_type": "graph",
                    "ref_id": entity.id,
                    "score": round(score, 3),
                    "meta": {
                        "key": entity.key,
                        "name": entity.name,
                        "type": entity.type,
                        "hop": entity.hop,
                        "chunk_ids": list(entity.chunk_ids),
                    },
                },
            )
        )

    for relation in result.relations:
        score = (relation.weight / max_weight) / (1 + relation.hop)
        source = names.get(relation.source_key, relation.source_key)
        target = names.get(relation.target_key, relation.target_key)
        scored.append(
            (
                score,
                f"{source} —{relation.description}→ {target}",
                {
                    "source_type": "graph",
                    "ref_id": relation.key,
                    "score": round(score, 3),
                    "meta": {
                        "key": relation.key,
                        "source_key": relation.source_key,
                        "target_key": relation.target_key,
                        "description": relation.description,
                        "hop": relation.hop,
                        "weight": relation.weight,
                        "chunk_ids": list(relation.chunk_ids),
                    },
                },
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    items = tuple(PromptItem(text, score) for score, text, _ in scored)
    refs = tuple(ref for _, _, ref in scored[:GRAPH_REF_LIMIT])
    return items, refs


def _persist_assistant(
    session: Session,
    ctx: AskContext,
    content: str,
    status: str,
    counter: TokenCounter,
    refs: list[dict[str, object]] | None = None,
) -> int:
    message = append_message(
        session,
        ctx.conversation_id,
        ctx.user_id,
        "assistant",
        content,
        token_count=counter.count(content),
        status=status,
        refs=refs,
    )
    return message.id


def _submit_memory(ctx: AskContext, answer: str) -> None:
    if should_skip(ctx.question, answer):
        return
    try:
        submit_memory_job(
            MemoryJob(
                user_id=ctx.user_id,
                question=ctx.question,
                answer=answer,
                source_message_id=ctx.user_message_id,
            )
        )
        logger.info(
            "memory_job_submitted",
            extra={"conversation_id": ctx.conversation_id},
        )
    except Exception:
        logger.exception("memory_job_submit_failed")


def _done_payload(
    message_id: int,
    input_tokens: int,
    output_tokens: int,
    started: float,
) -> dict[str, object]:
    return {
        "message_id": message_id,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
        "latency_ms": int((perf_counter() - started) * 1000),
    }


def stream_ask_events(
    ctx: AskContext,
    *,
    session_factory: Callable[[], Session] = _open_session,
    cancel_event: threading.Event | None = None,
    llm: LlmClient | None = None,
    embedder: EmbeddingService | None = None,
    counter: TokenCounter | None = None,
) -> Iterator[tuple[str, dict[str, object]]]:
    cancel = cancel_event or threading.Event()
    actual = counter or get_default_token_counter()
    session = session_factory()
    content = ""
    persisted = False
    usage: StreamUsage | None = None
    rewrite = None
    evidence = EMPTY_EVIDENCE
    refs: list[dict[str, object]] = []

    try:
        yield "state", {"state": "rewriting"}
        rewrite = rewrite_query(
            ctx.question, ctx.history, llm=llm, counter=actual
        )

        yield "state", {"state": "retrieving"}
        evidence = collect_evidence(
            ctx.kb,
            ctx.user_id,
            rewrite.query,
            session_factory=session_factory,
            embedder=embedder,
        )
        refs = dedupe_refs(list(evidence.refs))

        client = llm or get_llm_client()
        strict = ctx.kb is not None and ctx.kb.strict

        if strict and not evidence.has_evidence:
            content = STRICT_REFUSAL
            yield "delta", {"text": content}
            yield "refs", {"refs": []}
            message_id = _persist_assistant(
                session, ctx, content, "done", actual, refs=[]
            )
            persisted = True
            _submit_memory(ctx, content)
            logger.info(
                "ask_refused", extra={"conversation_id": ctx.conversation_id}
            )
            yield "done", _done_payload(message_id, 0, 0, ctx.started)
            return

        bundle = build_answer_prompt(
            memory=list(evidence.memory),
            knowledge=list(evidence.knowledge),
            graph=list(evidence.graph),
            history=ctx.history,
            question=ctx.question,
            no_evidence=not evidence.has_knowledge,
            counter=actual,
        )
        yield "state", {"state": "generating"}
        iterator, usage = client.stream_chat(
            [
                {"role": "system", "content": bundle.system},
                {"role": "user", "content": bundle.user},
            ],
            temperature=ANSWER_TEMPERATURE,
            max_tokens=ANSWER_MAX_TOKENS,
        )
        for text in iterator:
            if cancel.is_set():
                break
            if not text:
                continue
            content += text
            yield "delta", {"text": text}

        if cancel.is_set():
            logger.info(
                "ask_cancelled", extra={"conversation_id": ctx.conversation_id}
            )
            return

        if not content.strip():
            raise LlmError("empty answer content")

        yield "refs", {"refs": refs}
        message_id = _persist_assistant(
            session, ctx, content, "done", actual, refs=refs
        )
        persisted = True
        _submit_memory(ctx, content)
        logger.info(
            "ask_done",
            extra={
                "conversation_id": ctx.conversation_id,
                "rewritten": rewrite.rewritten,
                "knowledge_hits": len(evidence.knowledge),
                "graph_items": len(evidence.graph),
                "memory_items": len(evidence.memory),
                "refs": len(refs),
                "has_evidence": evidence.has_evidence,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "latency_ms": int((perf_counter() - ctx.started) * 1000),
            },
        )
        yield "done", _done_payload(
            message_id,
            usage.prompt_tokens,
            usage.completion_tokens or actual.count(content),
            ctx.started,
        )

    except LlmTimeout:
        logger.warning("ask_llm_timeout", extra={"stage": "answer"})
        yield "error", {"code": "LLM_TIMEOUT", "message": "模型响应超时"}
    except LlmError:
        logger.warning("ask_llm_error", extra={"stage": "answer"}, exc_info=True)
        yield "error", {"code": "LLM_FAILED", "message": "模型调用失败"}
    except Exception:
        logger.exception("ask_failed", extra={"stage": "pipeline"})
        yield "error", {"code": "SYS_INTERNAL_ERROR", "message": "服务器内部错误"}
    finally:
        if not persisted and content.strip():
            try:
                _persist_assistant(
                    session, ctx, content, "partial", actual, refs=refs
                )
                _submit_memory(ctx, content)
            except Exception:
                logger.exception("ask_partial_save_failed")
        session.close()
