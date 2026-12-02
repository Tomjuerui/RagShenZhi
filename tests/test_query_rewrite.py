
from app.rag.llm import LlmError, LlmReply, LlmTimeout
from app.services.query_rewrite import (
    REWRITE_MAX_CHARS,
    SYSTEM_PROMPT,
    clean_rewrite_output,
    rewrite_query,
)
from app.services.short_memory import HistoryMessage


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)

    def split(self, text: str, max_tokens: int) -> list[str]:
        return [text[i : i + max_tokens] for i in range(0, len(text), max_tokens)]

    def tail(self, text: str, token_count: int) -> str:
        return text[-token_count:] if token_count > 0 else ""


COUNTER = CharCounter()


class FakeRewriteLlm:
    def __init__(
        self,
        content: str = "《三体》的作者是谁？",
        error: Exception | None = None,
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
    ) -> None:
        self.content = content
        self.error = error
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[list[dict[str, str]]] = []

    def chat_with_usage(
        self, messages, *, timeout=None, temperature=0.0, max_tokens=4096
    ) -> LlmReply:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return LlmReply(
            self.content, self.prompt_tokens, self.completion_tokens
        )


def _history(count: int = 6) -> tuple[HistoryMessage, ...]:
    return tuple(
        HistoryMessage(
            role="user" if index % 2 == 0 else "assistant",
            content=f"m{index}",
            token_count=2,
            message_id=index + 1,
        )
        for index in range(count)
    )


def test_no_history_returns_original() -> None:
    llm = FakeRewriteLlm()

    result = rewrite_query("它的作者是谁？", (), llm=llm)

    assert result.query == "它的作者是谁？"
    assert result.rewritten is False
    assert result.reason == "no_history"
    assert llm.calls == []


def test_success_rewrites() -> None:
    llm = FakeRewriteLlm()

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "《三体》的作者是谁？"
    assert result.rewritten is True
    assert result.reason == "success"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert len(llm.calls) == 1


def test_strips_prefix_quotes_and_fences() -> None:
    content = '```\n改写后的问题：“《三体》的作者是谁？”\n```'

    assert clean_rewrite_output(content) == "《三体》的作者是谁？"


def test_first_line_only() -> None:
    llm = FakeRewriteLlm(content="《三体》的作者是谁？\n解释：……")

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "《三体》的作者是谁？"


def test_empty_output_falls_back() -> None:
    llm = FakeRewriteLlm(content="   ")

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "它的作者是谁？"
    assert result.reason == "empty_output"


def test_timeout_falls_back() -> None:
    llm = FakeRewriteLlm(error=LlmTimeout("timeout"))

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "它的作者是谁？"
    assert result.reason == "timeout"


def test_llm_error_falls_back() -> None:
    llm = FakeRewriteLlm(error=LlmError("boom"))

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "它的作者是谁？"
    assert result.reason == "llm_error"


def test_uses_last_4_messages() -> None:
    llm = FakeRewriteLlm()

    rewrite_query("它的作者是谁？", _history(6), llm=llm)

    prompt = llm.calls[0][1]["content"]
    for index in range(2, 6):
        assert f"m{index}" in prompt
    assert "m0" not in prompt
    assert "m1" not in prompt


def test_prompt_contains_rules_and_question() -> None:
    llm = FakeRewriteLlm()

    rewrite_query("它的作者是谁？", _history(2), llm=llm)

    messages = llm.calls[0]
    assert messages[0]["content"] == SYSTEM_PROMPT
    prompt = messages[1]["content"]
    assert "只输出改写后的问题" in prompt
    assert "用户：m0" in prompt
    assert "助手：m1" in prompt
    assert "它的作者是谁？" in prompt


def test_usage_falls_back_to_counter() -> None:
    llm = FakeRewriteLlm(prompt_tokens=0, completion_tokens=0)

    result = rewrite_query(
        "它的作者是谁？", _history(2), llm=llm, counter=COUNTER
    )

    assert result.prompt_tokens > 0
    assert result.completion_tokens == len(result.query)


def test_too_long_output_falls_back() -> None:
    llm = FakeRewriteLlm(content="x" * (REWRITE_MAX_CHARS + 1))

    result = rewrite_query("它的作者是谁？", _history(2), llm=llm)

    assert result.query == "它的作者是谁？"
    assert result.reason == "too_long"


def test_empty_question() -> None:
    llm = FakeRewriteLlm()

    result = rewrite_query("   ", _history(2), llm=llm)

    assert result.query == "   "
    assert result.reason == "empty_question"
    assert llm.calls == []
