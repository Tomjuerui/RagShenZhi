"""跨会话长期记忆演示（PRD S5/S6）。

终端一键复现：
  A 会话说偏好 -> 等待异步抽取 -> B 会话召回 -> 删除召回的记忆 -> C 会话不再命中。

只使用 Python 标准库；不依赖 httpx/requests。
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_USER_ID = "demo-m4"
DEFAULT_PREFERENCE = "请记住：我以后都用中文回答，并且偏好简洁的回答。"
DEFAULT_RECALL = "我偏好什么样的回答风格？"


class DemoError(RuntimeError):
    pass


class Api:
    def __init__(self, base_url: str, user_id: str, ask_timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_id = user_id
        self.ask_timeout = ask_timeout

    def health(self) -> None:
        with urllib.request.urlopen(
            f"{self.base_url}/health", timeout=10
        ) as response:
            if response.status != 200:
                raise DemoError(f"health check failed: {response.status}")

    def _request(self, method: str, path: str, payload=None, timeout=30):
        headers = {"X-User-Id": self.user_id}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}/api{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else None
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise DemoError(f"{method} {path} -> {exc.code}: {detail}") from exc

    def get(self, path: str, timeout=30):
        return self._request("GET", path, timeout=timeout)

    def post(self, path: str, payload):
        return self._request("POST", path, payload)

    def delete(self, path: str, payload=None):
        return self._request("DELETE", path, payload)

    def ask(self, conversation_id: int, question: str) -> list[tuple[str, dict]]:
        payload = json.dumps({"question": question}, ensure_ascii=False).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/conversations/{conversation_id}/ask",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "X-User-Id": self.user_id,
            },
            method="POST",
        )
        events: list[tuple[str, dict]] = []
        event = None
        data_lines: list[str] = []
        started = False
        try:
            with urllib.request.urlopen(
                request, timeout=self.ask_timeout
            ) as response:
                for raw in response:
                    line = raw.decode("utf-8").rstrip("\r\n")
                    if line == "":
                        if event is not None and data_lines:
                            data = json.loads("\n".join(data_lines))
                            events.append((event, data))
                            if event == "delta":
                                if not started:
                                    print("[assistant] ", end="", flush=True)
                                    started = True
                                print(data.get("text", ""), end="", flush=True)
                            elif event == "state":
                                print(f"[state] {data.get('state')}")
                            elif event == "error":
                                print(f"[error] {data}")
                        event = None
                        data_lines = []
                    elif line.startswith(":"):
                        continue
                    elif line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise DemoError(f"ask -> {exc.code}: {detail}") from exc
        print()
        return events


def event_refs(events: list[tuple[str, dict]]) -> list[dict]:
    for event, data in events:
        if event == "refs":
            return data.get("refs", [])
    return []


def event_done(events: list[tuple[str, dict]]) -> dict | None:
    for event, data in events:
        if event == "done":
            return data
    return None


def event_text(events: list[tuple[str, dict]]) -> str:
    return "".join(data["text"] for event, data in events if event == "delta")


def active_memories(api: Api) -> list[dict]:
    return api.get("/memories?status=active&size=100")["items"]


def reset_user(api: Api) -> None:
    cleared = api.delete("/memories", {"confirm": "清空"})
    conversations = api.get("/conversations")
    for conversation in conversations:
        api.delete(f"/conversations/{conversation['id']}")
    print(
        f"[reset] memories cleared: {cleared['deleted']}, "
        f"conversations deleted: {len(conversations)}"
    )


def wait_for_new_memories(
    api: Api, baseline: set[str], timeout: float
) -> list[dict]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        fresh = [
            item for item in active_memories(api) if str(item["id"]) not in baseline
        ]
        if fresh:
            return fresh
        print(".", end="", flush=True)
        time.sleep(2)
    print()
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="ShenZhi M4 S5/S6 跨会话记忆演示")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--user-id", default=DEFAULT_USER_ID)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--memory-timeout", type=float, default=60.0)
    parser.add_argument("--no-reset", dest="reset", action="store_false")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--preference-question", default=DEFAULT_PREFERENCE)
    parser.add_argument("--recall-question", default=DEFAULT_RECALL)
    args = parser.parse_args()

    api = Api(args.base_url, args.user_id, args.timeout)

    print("=== 0. 准备 ===")
    api.health()
    print("[health] ok")
    if args.reset:
        reset_user(api)

    baseline = {str(item["id"]) for item in active_memories(api)}
    print(f"[baseline] active memories: {len(baseline)}")

    print("\n=== 1. 会话 A：说偏好 ===")
    conversation_a = api.post("/conversations", {})["id"]
    events_a = api.ask(conversation_a, args.preference_question)
    done_a = event_done(events_a)
    if done_a is None or not event_text(events_a).strip():
        raise DemoError("A 会话没有生成有效回答")
    print(f"[done] message_id={done_a['message_id']}")

    print(f"\n=== 2. 等待记忆抽取（最多 {args.memory_timeout}s）===")
    facts = wait_for_new_memories(api, baseline, args.memory_timeout)
    if not facts:
        raise DemoError(
            "等待超时：没有新记忆。检查后端 memory_extract_* 日志，"
            "或确认 LLM 网关是否可用。"
        )
    for fact in facts:
        print(
            f"[memory] #{fact['id']} {fact['content']} "
            f"(importance={fact['importance']})"
        )

    print("\n=== 3. 会话 B：跨会话召回（S5）===")
    conversation_b = api.post("/conversations", {})["id"]
    events_b = api.ask(conversation_b, args.recall_question)
    memory_refs = [
        ref for ref in event_refs(events_b) if ref["source_type"] == "memory"
    ]
    if not memory_refs:
        raise DemoError(
            "S5 FAIL：B 会话没有 memory 引用。"
            "可换用脚本默认问法（I-031），或查看 memory_recall_done 日志。"
        )
    target = str(memory_refs[0]["ref_id"])
    print(
        f"[refs] memory #{target} score={memory_refs[0].get('score')} "
        f"content={memory_refs[0].get('meta', {}).get('content')}"
    )
    print(f"PASS: S5 召回 {len(memory_refs)} 条记忆，target=#{target}")

    print("\n=== 4. S6：删除召回的记忆 ===")
    api.delete(f"/memories/{target}")
    print(f"[deleted] #{target}")
    remaining = [item for item in active_memories(api) if str(item["id"]) != target]
    print(f"[active memories] {len(remaining)}")
    deleted_items = api.get("/memories?status=deleted&size=100")["items"]
    if target not in {str(item["id"]) for item in deleted_items}:
        raise DemoError(f"S6 FAIL：#{target} 没有进入 deleted 列表")

    print("\n=== 5. 会话 C：删除后不再命中（S6）===")
    conversation_c = api.post("/conversations", {})["id"]
    events_c = api.ask(conversation_c, args.recall_question)
    refs_c = event_refs(events_c)
    if any(
        ref["source_type"] == "memory" and str(ref["ref_id"]) == target
        for ref in refs_c
    ):
        raise DemoError(f"S6 FAIL：被删除的 #{target} 仍在 C 会话引用中")
    print(f"PASS: 已删除的 #{target} 不再出现（C 引用 {len(refs_c)} 条）")

    if args.cleanup:
        print("\n=== 6. 清理演示数据 ===")
        reset_user(api)

    print("\n=== SUMMARY ===")
    print("S5: PASS")
    print("S6: PASS")
    if not args.cleanup:
        print(
            "\n浏览器录屏动线见 docx/教学/T4.5-跨会话演示脚本.md 第 4.6 节；"
            "脚本用户是 demo-m4，浏览器用户 id 不同，两套数据互不影响。"
        )
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except DemoError as exc:
        print(f"\nFAIL: {exc}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - 演示脚本需要统一失败出口
        print(f"\nFAIL: {type(exc).__name__}: {exc}")
        sys.exit(1)
