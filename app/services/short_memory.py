from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.rag.splitter import TokenCounter, get_default_token_counter
from app.services.conversations import list_messages

HISTORY_MAX_MESSAGES = 20
HISTORY_MAX_TOKENS = 3000
USER_MESSAGE_TRUNCATE_TOKENS = 1500


@dataclass(frozen=True)
class HistoryMessage:
    role: str
    content: str
    token_count: int
    message_id: int | None = None


@dataclass(frozen=True)
class ShortHistory:
    messages: tuple[HistoryMessage, ...]
    token_count: int
    dropped_messages: int


def truncate_middle(
    text: str, max_tokens: int, counter: TokenCounter
) -> str:
    if counter.count(text) <= max_tokens:
        return text
    head_budget = max_tokens // 2
    tail_budget = max_tokens - head_budget - 2  # 预留省略号
    head = counter.split(text, head_budget)[0] if head_budget else ""
    tail = counter.tail(text, tail_budget) if tail_budget else ""
    return head + "……" + tail


def select_short_history(
    messages: list[HistoryMessage],
    *,
    max_messages: int = HISTORY_MAX_MESSAGES,
    max_tokens: int = HISTORY_MAX_TOKENS,
    truncate_user_tokens: int = USER_MESSAGE_TRUNCATE_TOKENS,
    counter: TokenCounter | None = None,
) -> ShortHistory:
    actual = counter or get_default_token_counter()
    eligible = [
        message
        for message in messages
        if message.role in {"user", "assistant"}
    ]
    recent = eligible[-max_messages:]

    selected: list[HistoryMessage] = []
    total = 0
    for message in reversed(recent):
        content = message.content
        tokens = message.token_count or actual.count(content)
        if message.role == "user" and tokens > truncate_user_tokens:
            content = truncate_middle(content, truncate_user_tokens, actual)
            tokens = actual.count(content)
        if total + tokens > max_tokens:
            break
        selected.append(
            HistoryMessage(
                role=message.role,
                content=content,
                token_count=tokens,
                message_id=message.message_id,
            )
        )
        total += tokens

    selected.reverse()
    return ShortHistory(
        messages=tuple(selected),
        token_count=total,
        dropped_messages=len(eligible) - len(selected),
    )


def load_short_history(
    session: Session,
    conversation_id: int,
    user_id: str,
    *,
    max_messages: int = HISTORY_MAX_MESSAGES,
    max_tokens: int = HISTORY_MAX_TOKENS,
    counter: TokenCounter | None = None,
) -> ShortHistory:
    actual_messages = max(1, min(max_messages, 100))
    page = list_messages(
        session, conversation_id, user_id, None, actual_messages
    )
    messages = [
        HistoryMessage(
            role=item.role,
            content=item.content,
            token_count=item.token_count,
            message_id=item.id,
        )
        for item in page.items
    ]
    return select_short_history(
        messages,
        max_messages=actual_messages,
        max_tokens=max_tokens,
        counter=counter,
    )
