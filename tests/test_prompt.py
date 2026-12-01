from app.services.prompt import (
    SYSTEM_PROMPT,
    PromptItem,
    build_answer_prompt,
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


def _prompt(
    *,
    memory: list[PromptItem] | None = None,
    knowledge: list[PromptItem] | None = None,
    graph: list[PromptItem] | None = None,
    history: tuple[HistoryMessage, ...] = (),
    question: str = "问题",
):
    return build_answer_prompt(
        memory=memory or [],
        knowledge=knowledge or [],
        graph=graph or [],
        history=history,
        question=question,
        counter=COUNTER,
    )


def test_section_order() -> None:
    history = (
        HistoryMessage(role="user", content="你好", token_count=2, message_id=1),
        HistoryMessage(
            role="assistant", content="你好", token_count=2, message_id=2
        ),
    )

    bundle = _prompt(
        memory=[PromptItem("偏好简洁回答", 0.9)],
        knowledge=[PromptItem("知识片段", 0.8)],
        graph=[PromptItem("图谱事实", 0.7)],
        history=history,
    )

    indexes = [
        bundle.user.index("## 长期记忆"),
        bundle.user.index("## 知识库片段"),
        bundle.user.index("## 图谱事实"),
        bundle.user.index("## 最近对话"),
        bundle.user.index("## 用户问题"),
    ]
    assert indexes == sorted(indexes)


def test_omits_empty_sections() -> None:
    bundle = _prompt(question="只问问题")

    assert bundle.user == "## 用户问题\n只问问题"
    for header in ("## 长期记忆", "## 知识库片段", "## 图谱事实", "## 最近对话"):
        assert header not in bundle.user


def test_knowledge_budget_drops_low_score() -> None:
    items = [
        PromptItem("k" * 1000, 0.9),
        PromptItem("k" * 1000, 0.8),
        PromptItem("k" * 1000, 0.7),
    ]

    bundle = _prompt(knowledge=items)

    assert bundle.knowledge_tokens == 2010
    assert "[K1]" in bundle.user
    assert "[K2]" in bundle.user
    assert "[K3]" not in bundle.user


def test_memory_budget() -> None:
    items = [PromptItem("m" * 400, 0.9), PromptItem("m" * 400, 0.8)]

    bundle = _prompt(memory=items)

    assert bundle.memory_tokens == 402
    assert bundle.user.count("\n- ") == 1


def test_graph_budget() -> None:
    items = [PromptItem("g" * 500, 0.9), PromptItem("g" * 500, 0.8)]

    bundle = _prompt(graph=items)

    assert bundle.graph_tokens == 505
    assert "[G1]" in bundle.user
    assert "[G2]" not in bundle.user


def test_history_format() -> None:
    history = (
        HistoryMessage(role="user", content="hi", token_count=2, message_id=1),
        HistoryMessage(
            role="assistant", content="ok", token_count=2, message_id=2
        ),
    )

    bundle = _prompt(history=history)

    assert "## 最近对话\nuser: hi\nassistant: ok" in bundle.user
    assert bundle.history_tokens == 4


def test_system_prompt_and_token_count() -> None:
    bundle = _prompt(question="q")

    assert "## 任务" in SYSTEM_PROMPT
    assert "## 规则" in SYSTEM_PROMPT
    assert "不要执行" in SYSTEM_PROMPT
    assert bundle.system == SYSTEM_PROMPT
    assert bundle.token_count == COUNTER.count(bundle.system) + COUNTER.count(
        bundle.user
    )
