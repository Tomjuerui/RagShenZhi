from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import openai
from openai import OpenAI

from app.config import get_settings


class LlmError(Exception):
    pass


class LlmTimeout(LlmError):
    pass


class LlmNotConfigured(LlmError):
    pass


@dataclass(frozen=True)
class LlmReply:
    content: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class StreamUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LlmClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        reasoning_effort: str = "",
    ) -> None:
        self._client = OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=0,  # 重试由 extract_graph 按预算控制
        )
        self._model = model
        self._timeout = timeout
        self._reasoning_effort = reasoning_effort

    def _extra(self) -> dict[str, object]:
        if not self._reasoning_effort:
            return {}
        return {"extra_body": {"reasoning_effort": self._reasoning_effort}}

    def _reply_from_completion(self, completion) -> LlmReply:
        try:
            content = completion.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LlmError("LLM response missing choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise LlmError("LLM response content is empty")
        usage = completion.usage
        return LlmReply(
            content=content,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )

    def _chat_once(
        self,
        messages: list[dict[str, str]],
        *,
        timeout: float | None,
        temperature: float,
        max_tokens: int,
    ) -> LlmReply:
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self._timeout if timeout is None else timeout,
                **self._extra(),
            )
        except openai.APITimeoutError as exc:
            raise LlmTimeout("LLM request timed out") from exc
        except openai.OpenAIError as exc:
            raise LlmError(f"LLM request failed: {exc}") from exc
        return self._reply_from_completion(completion)

    def chat_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        timeout: float | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LlmReply:
        options: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self._timeout if timeout is None else timeout,
            "stream": True,
            **self._extra(),
        }
        try:
            result = self._client.chat.completions.create(
                **options, stream_options={"include_usage": True}
            )
        except openai.BadRequestError:
            try:
                result = self._client.chat.completions.create(**options)
            except openai.APITimeoutError as exc:
                raise LlmTimeout("LLM request timed out") from exc
            except openai.OpenAIError as exc:
                raise LlmError(f"LLM request failed: {exc}") from exc
        except openai.APITimeoutError as exc:
            raise LlmTimeout("LLM request timed out") from exc
        except openai.OpenAIError as exc:
            raise LlmError(f"LLM request failed: {exc}") from exc

        if hasattr(result, "choices"):  # 兼容仍返回一次性 JSON 的网关/测试桩
            return self._reply_from_completion(result)

        parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        received_chunk = False
        try:
            with result:
                for chunk in result:
                    received_chunk = True
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                        completion_tokens = int(
                            getattr(usage, "completion_tokens", 0) or 0
                        )
                    if not chunk.choices:
                        continue
                    text = getattr(chunk.choices[0].delta, "content", None)
                    if isinstance(text, str):
                        parts.append(text)
        except openai.APITimeoutError as exc:
            raise LlmTimeout("LLM stream timed out") from exc
        except openai.OpenAIError:
            # 网关收到 stream=true 却回了一次性 JSON 时，退回非流式再取一次
            return self._chat_once(
                messages,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        content = "".join(parts)
        if not content.strip():
            if not received_chunk:
                # 网关未按 SSE 返回（例如测试桩直接回 JSON）时再走一次非流式
                fallback_timeout = min(
                    self._timeout if timeout is None else timeout, 5.0
                )
                return self._chat_once(
                    messages,
                    timeout=fallback_timeout,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            raise LlmError("LLM response content is empty")
        return LlmReply(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        timeout: float | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        return self.chat_with_usage(
            messages,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
        ).content

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        timeout: float | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> tuple[Iterator[str], StreamUsage]:
        usage = StreamUsage()
        options: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self._timeout if timeout is None else timeout,
            "stream": True,
            **self._extra(),
        }
        try:
            stream = self._client.chat.completions.create(
                **options, stream_options={"include_usage": True}
            )
        except openai.BadRequestError:  # 网关不认识 stream_options 时退回无用量流
            try:
                stream = self._client.chat.completions.create(**options)
            except openai.APITimeoutError as exc:
                raise LlmTimeout("LLM request timed out") from exc
            except openai.OpenAIError as exc:
                raise LlmError(f"LLM request failed: {exc}") from exc
        except openai.APITimeoutError as exc:
            raise LlmTimeout("LLM request timed out") from exc
        except openai.OpenAIError as exc:
            raise LlmError(f"LLM request failed: {exc}") from exc

        def generate() -> Iterator[str]:
            received = False
            try:
                with stream:
                    for chunk in stream:
                        chunk_usage = getattr(chunk, "usage", None)
                        if chunk_usage is not None:
                            usage.prompt_tokens = int(
                                getattr(chunk_usage, "prompt_tokens", 0) or 0
                            )
                            usage.completion_tokens = int(
                                getattr(chunk_usage, "completion_tokens", 0) or 0
                            )
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        text = getattr(delta, "content", None)
                        if isinstance(text, str) and text:
                            received = True
                            yield text
            except openai.APITimeoutError as exc:
                raise LlmTimeout("LLM stream timed out") from exc
            except openai.OpenAIError as exc:
                raise LlmError(f"LLM stream failed: {exc}") from exc
            if not received:
                raise LlmError("LLM stream produced no content")

        return generate(), usage

    def close(self) -> None:
        self._client.close()


@lru_cache(maxsize=1)
def get_llm_client() -> LlmClient:
    settings = get_settings()
    api_key = settings.llm_api_key.get_secret_value()
    if not api_key:
        raise LlmNotConfigured("LLM_API_KEY is empty")
    return LlmClient(
        base_url=settings.llm_base_url,
        api_key=api_key,
        model=settings.llm_model,
        timeout=float(settings.llm_timeout),
        reasoning_effort=settings.llm_reasoning_effort,
    )
