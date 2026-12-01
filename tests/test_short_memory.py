from app.services.short_memory import (
    HistoryMessage,
    select_short_history,
    truncate_middle,
)


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [text[i : i + max_tokens] for i in range(0, len(text), max_tokens)]

    def tail(self, text: str, token_count: int) -> str:
        return text[-token_count:] if token_count > 0 else ""


COUNTER = CharCounter()


def _messages(count: int, content_size: int = 2) -> list[HistoryMessage]:
    return [
        HistoryMessage(
            role="user" if index % 2 == 0 else "assistant",
            content=(f"m{index}" if content_size == 2 else f"m{index}" + "x" * content_size),
            token_count=0,
            message_id=index + 1,
        )
        for index in range(count)
    ]


def test_takes_latest_20_messages() -> None:
    messages = _messages(25)

    history = select_short_history(
        messages, max_tokens=100000, counter=COUNTER
    )

    assert [message.content for message in history.messages] == [
        f"m{index}" for index in range(5, 25)
    ]
    assert history.dropped_messages == 5
    assert history.token_count == sum(
        len(message.content) for message in history.messages
    )


def test_token_budget_3000() -> None:
    messages = [
        HistoryMessage(
            role="user" if index % 2 == 0 else "assistant",
            content="x" * 200,
            token_count=0,
            message_id=index + 1,
        )
        for index in range(20)
    ]

    history = select_short_history(messages, counter=COUNTER)

    assert history.token_count <= 3000
    assert len(history.messages) == 15
    assert [message.message_id for message in history.messages] == list(
        range(6, 21)
    )
    assert history.dropped_messages == 5


def test_drops_oldest_first() -> None:
    messages = [
        HistoryMessage(
            role="user",
            content=f"old-{index}" + "x" * 500,
            token_count=0,
            message_id=index + 1,
        )
        for index in range(10)
    ]

    history = select_short_history(messages, counter=COUNTER)

    contents = [message.content for message in history.messages]
    assert contents[-1].startswith("old-9")
    assert all("old-0" not in content for content in contents)
    assert len(contents) == 5


def test_truncates_long_user_message() -> None:
    text = "a" * 2000
    messages = [
        HistoryMessage(role="user", content=text, token_count=0, message_id=1)
    ]

    history = select_short_history(messages, counter=COUNTER)

    content = history.messages[0].content
    assert len(content) < len(text)
    assert "……" in content
    assert content.startswith("a") and content.endswith("a")
    assert history.messages[0].token_count <= 1500


def test_does_not_truncate_assistant() -> None:
    text = "b" * 2000
    messages = [
        HistoryMessage(
            role="assistant", content=text, token_count=0, message_id=1
        )
    ]

    history = select_short_history(messages, counter=COUNTER)

    assert history.messages[0].content == text
    assert history.messages[0].token_count == 2000


def test_empty_history() -> None:
    history = select_short_history([], counter=COUNTER)

    assert history.messages == ()
    assert history.token_count == 0
    assert history.dropped_messages == 0


def test_truncate_middle_keeps_head_and_tail() -> None:
    text = "0123456789" * 300

    truncated = truncate_middle(text, 100, COUNTER)

    assert truncated.startswith("0123456789")
    assert truncated.endswith("0123456789")
    assert "……" in truncated
    assert COUNTER.count(truncated) <= 100
