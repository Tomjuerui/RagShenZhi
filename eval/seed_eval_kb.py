"""重建 eval-corpus 知识库、上传语料并解析 gold_chunk_ids。

用法：
    uv run python eval/seed_eval_kb.py --base-url http://127.0.0.1:8001
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

KB_NAME = "eval-corpus"
EVAL_DIR = ROOT / "eval"
TERMINAL = {"done", "failed"}
POLL_INTERVAL = 3
POLL_TIMEOUT = 600
DISTRACTOR_DOCS = {"09-合作伙伴.md", "10-制度与干扰.md"}
GRAPH_RETRIES = 6


class SeedError(RuntimeError):
    pass


def api(method: str, url: str, user_id: str, body=None, raw=False, attempts=3):
    headers = {"X-User-Id": user_id}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
                if raw:
                    return response.status, payload
                return response.status, json.loads(payload) if payload else None
        except urllib.error.HTTPError as exc:
            if exc.code >= 500 and attempt < attempts:
                time.sleep(2 * attempt)
                continue
            raise SeedError(f"{method} {url} -> {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, ConnectionResetError, TimeoutError) as exc:
            if attempt == attempts:
                raise SeedError(f"{method} {url} -> {exc}") from exc
            print(f"[api] {method} {url} transient error, retry {attempt}/{attempts - 1}: {exc}")
            time.sleep(2 * attempt)
    raise SeedError(f"{method} {url} -> exhausted retries")


def upload(base_url: str, user_id: str, kb_id: int, path: Path) -> dict:
    boundary = uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="index"\r\n\r\n'
        "true\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: text/markdown\r\n\r\n"
    ).encode()
    body = path.read_text(encoding="utf-8").encode()
    payload = head + body + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{base_url}/api/kbs/{kb_id}/documents",
        data=payload,
        headers={
            "X-User-Id": user_id,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def wait_indexing(base_url: str, user_id: str, kb_id: int) -> list[dict]:
    deadline = time.time() + POLL_TIMEOUT
    while True:
        _, documents = api("GET", f"{base_url}/api/kbs/{kb_id}/documents", user_id)
        pending = [
            doc
            for doc in documents
            if doc["embed_status"] not in TERMINAL or doc["graph_status"] not in TERMINAL
        ]
        if not pending:
            return documents
        if time.time() > deadline:
            raise SeedError(f"index timeout, still pending: {[d['title'] for d in pending]}")
        time.sleep(POLL_INTERVAL)


def graph_vertex_count(base_url: str, user_id: str, doc_id: int) -> int:
    _, graph = api("GET", f"{base_url}/api/documents/{doc_id}/graph", user_id)
    return len(graph.get("vertices", []))


def wait_document_graph(base_url: str, user_id: str, kb_id: int, doc_id: int) -> dict:
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        _, documents = api("GET", f"{base_url}/api/kbs/{kb_id}/documents", user_id)
        doc = next(item for item in documents if item["id"] == doc_id)
        if doc["graph_status"] in TERMINAL:
            return doc
        time.sleep(POLL_INTERVAL)
    raise SeedError(f"graph reindex timeout for doc {doc_id}")


def ensure_graphs(base_url: str, user_id: str, kb_id: int, documents: list[dict]) -> None:
    """推理模型偶发空响应会让整篇图谱被跳过，这里按文档校验并重试。"""
    for doc in documents:
        distractor = doc["title"] in DISTRACTOR_DOCS
        for attempt in range(1, GRAPH_RETRIES + 1):
            if graph_vertex_count(base_url, user_id, doc["id"]) > 0 or distractor:
                break
            print(f"[graph] {doc['title']} vertices=0, retry {attempt}/{GRAPH_RETRIES}")
            api(
                "POST",
                f"{base_url}/api/documents/{doc['id']}/index",
                user_id,
                {"types": ["graph"], "force": True},
            )
            result = wait_document_graph(base_url, user_id, kb_id, doc["id"])
            if result["graph_status"] == "failed":
                raise SeedError(f"graph reindex failed: {doc['title']} {result['error']}")
        if graph_vertex_count(base_url, user_id, doc["id"]) == 0:
            if distractor:
                print(f"[graph] WARN distractor graph empty, ignored: {doc['title']}")
            else:
                raise SeedError(f"graph still empty after {GRAPH_RETRIES} attempts: {doc['title']}")


def load_chunks(database_url: str, kb_id: int) -> dict[str, list[tuple[int, str]]]:
    sql = """
        SELECT d.title, c.id, c.content
        FROM chunk c
        JOIN document d ON d.id = c.doc_id
        WHERE d.kb_id = %s
        ORDER BY d.id, c.id
    """
    by_doc: dict[str, list[tuple[int, str]]] = {}
    with psycopg.connect(database_url, connect_timeout=5) as conn:
        for title, chunk_id, content in conn.execute(sql, (kb_id,)):
            by_doc.setdefault(title, []).append((chunk_id, content))
    return by_doc


def resolve(spec: list[dict], chunks_by_doc: dict[str, list[tuple[int, str]]]) -> list[dict]:
    resolved = []
    for item in spec:
        gold_ids: list[int] = []
        for gold in item.get("gold", []):
            doc = gold["doc"]
            evidence = gold["evidence"]
            candidates = chunks_by_doc.get(doc)
            if not candidates:
                raise SeedError(f"{item['id']}: document not found: {doc}")
            hits = [(cid, content) for cid, content in candidates if evidence in content]
            if not hits:
                raise SeedError(f"{item['id']}: evidence not found in {doc}: {evidence!r}")
            if len(hits) > 1:
                print(f"[resolve] {item['id']} hits={len(hits)} (overlap), take first")
            gold_ids.append(hits[0][0])
        row = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "gold_chunk_ids": gold_ids,
        }
        if "gold_entities" in item:
            row["gold_entities"] = item["gold_entities"]
        resolved.append(row)
    return sorted(resolved, key=lambda row: row["id"])


def main() -> int:
    parser = argparse.ArgumentParser(description="seed eval-corpus KB and resolve gold chunk ids")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--user-id", default="eval-runner")
    parser.add_argument("--corpus-dir", type=Path, default=EVAL_DIR / "corpus")
    parser.add_argument("--spec", type=Path, default=EVAL_DIR / "questions_spec.jsonl")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "questions.jsonl")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse existing eval-corpus KB instead of recreating it",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        api("GET", f"{base_url}/health", args.user_id)
        _, kbs = api("GET", f"{base_url}/api/kbs", args.user_id)
        existing = next((kb for kb in kbs if kb["name"] == KB_NAME), None)

        if args.resume and existing:
            kb_id = existing["id"]
            print(f"[seed] resume kb_id={kb_id} (skip recreate/upload)")
        else:
            if existing:
                api("DELETE", f"{base_url}/api/kbs/{existing['id']}", args.user_id)
                print(f"[seed] removed existing kb_id={existing['id']}")
            status, kb = api(
                "POST",
                f"{base_url}/api/kbs",
                args.user_id,
                {"name": KB_NAME, "strict": True},
            )
            if status != 201:
                raise SeedError(f"create kb returned {status}")
            kb_id = kb["id"]
            print(f"[seed] kb_id={kb_id} name={KB_NAME} strict={kb['strict']}")

            corpus_files = sorted(args.corpus_dir.glob("*.md"))
            if len(corpus_files) != 10:
                raise SeedError(f"expected 10 corpus files, found {len(corpus_files)}")
            for path in corpus_files:
                upload(base_url, args.user_id, kb_id, path)
            print(f"[seed] uploaded {len(corpus_files)} documents, waiting indexing...")

        documents = wait_indexing(base_url, args.user_id, kb_id)
        if len(documents) != 10:
            raise SeedError(f"expected 10 documents in {KB_NAME}, found {len(documents)}")
        failed = [d for d in documents if "failed" in (d["embed_status"], d["graph_status"])]
        if failed:
            for doc in failed:
                print(
                    f"[seed] FAILED {doc['title']} embed={doc['embed_status']} "
                    f"graph={doc['graph_status']} error={doc['error']}"
                )
            raise SeedError("indexing failed")
        print(
            "[seed] indexed:",
            ", ".join(f"{d['title']}({d['embed_status']}/{d['graph_status']})" for d in documents),
        )
        ensure_graphs(base_url, args.user_id, kb_id, documents)
        print("[seed] graph verified non-empty for all documents")

        spec = [
            json.loads(line)
            for line in args.spec.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chunks_by_doc = load_chunks(get_settings().database_url.get_secret_value(), kb_id)
        total_chunks = sum(len(items) for items in chunks_by_doc.values())
        print(f"[seed] documents={len(chunks_by_doc)} chunks={total_chunks}")

        resolved = resolve(spec, chunks_by_doc)
        args.out.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in resolved),
            encoding="utf-8",
        )

        counts = Counter(row["category"] for row in resolved)
        gold_ids = {cid for row in resolved for cid in row["gold_chunk_ids"]}
        print(
            f"[resolve] questions={len(resolved)} single={counts['single']} "
            f"multi={counts['multi']} unanswerable={counts['unanswerable']} "
            f"gold_chunks={len(gold_ids)} -> {args.out}"
        )
    except SeedError as exc:
        print(f"[seed] ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
