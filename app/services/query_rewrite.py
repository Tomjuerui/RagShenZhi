import logging
import re
import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.rag.llm import (
    LlmClient,
    LlmError,
    LlmTimeout,
    get_llm_client,
)
from app.rag.splitter import TokenCounter, get_default_token_counter
from app.services.short_memory import HistoryMessage, load_short_history

logger = logging.getLogger("app.query_rewrite")

REWRITE_TIMEOUT = 20.0
REWRITE_HISTORY_MESSAGES = 4
REWRITE_MAX_TOKENS = 512
REWRITE_MAX_CHARS = 500

SYSTEM_PROMPT = "你是检索查询改写器，只输出改写后的问题。"

PROMPT_TEMPLATE = (
    "你是检索查询改写器。请根据最近对话，把用户最后一句话改写成一个"
    "不依赖上下文、可独立检索的问题。\n\n"
    "规则：\n"
    "1. 只输出改写后的问题，不要解释、不要回答。\n"
    "2. 补全代词与省略的主语/宾语，保留专有名词。\n"
    "3. 如果当前问题本身已完整，原样输出。\n"
    "4. 不要引入对话中不存在的信息。\n\n"
    "最近对话：\n"
    "{history}\n\n"
    "当前问题：\n"
    "{question}"
)


@dataclass(frozen=True)
class RewriteResult:
    query: str
    rewritten: bool
    reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


def build_rewrite_prompt(
    history: tuple[HistoryMessage, ...], question: str
) -> str:
    history_text = "\n".join(
        f"用户：{message.content}"
        if message.role == "user"
        else f"助手：{message.content}"
        for message in history
    )
    return PROMPT_TEMPLATE.replace("{history}", history_text).replace(
        "{question}", question
    )


def clean_rewrite_output(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(r"^(改写后的问题|改写结果|问题)\s*[:：]\s*", "", line)
    return line.strip().strip("\"'“”")


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def rewrite_query(
    question: str,
    history: tuple[HistoryMessage, ...],
    *,
    llm: LlmClient | None = None,
    timeout: float = REWRITE_TIMEOUT,
    counter: TokenCounter | None = None,
) -> RewriteResult:
    started = time.perf_counter()

    if not question or not question.strip():
        return RewriteResult(question, False, "empty_question", 0, 0, 0)
    recent = history[-REWRITE_HISTORY_MESSAGES:]
    if not recent:
        return RewriteResult(question, False, "no_history", 0, 0, 0)

    prompt = build_rewrite_prompt(recent, question)
    client = llm or get_llm_client()
    try:
        reply = client.chat_with_usage(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            timeout=timeout,
            temperature=0.0,
            max_tokens=REWRITE_MAX_TOKENS,
        )
    except LlmTimeout:
        logger.warning("query_rewrite_timeout")
        return RewriteResult(question, False, "timeout", 0, 0, _ms(started))
    except LlmError:
        logger.warning("query_rewrite_error", exc_info=True)
        return RewriteResult(question, False, "llm_error", 0, 0, _ms(started))

    cleaned = clean_rewrite_output(reply.content)
    if not cleaned:
        return RewriteResult(
            question, False, "empty_output", 0, 0, _ms(started)
        )
    if len(cleaned) > REWRITE_MAX_CHARS:
        return RewriteResult(question, False, "too_long", 0, 0, _ms(started))

    prompt_tokens = reply.prompt_tokens
    completion_tokens = reply.completion_tokens
    if not prompt_tokens or not completion_tokens:
        actual = counter or get_default_token_counter()
        prompt_tokens = prompt_tokens or (
            actual.count(prompt) + actual.count(SYSTEM_PROMPT)
        )
        completion_tokens = completion_tokens or actual.count(cleaned)

    logger.info(
        "query_rewrite_done",
        extra={
            "rewritten": cleaned != question,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": _ms(started),
        },
    )
    return RewriteResult(
        cleaned,
        True,
        "success",
        prompt_tokens,
        completion_tokens,
        _ms(started),
    )


def rewrite_query_for_conversation(
    session: Session,
    conversation_id: int,
    user_id: str,
    question: str,
    *,
    llm: LlmClient | None = None,
    timeout: float = REWRITE_TIMEOUT,
    counter: TokenCounter | None = None,
) -> RewriteResult:
    history = load_short_history(
        session,
        conversation_id,
        user_id,
        max_messages=REWRITE_HISTORY_MESSAGES,
        counter=counter,
    )
    return rewrite_query(
        question,
        history.messages,
        llm=llm,
        timeout=timeout,
        counter=counter,
    )
