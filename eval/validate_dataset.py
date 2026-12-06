"""校验 eval/questions.jsonl 与稳定规格、数据库切片的一致性。"""

import json
import sys
from collections import Counter
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

EVAL_DIR = ROOT / "eval"
KB_NAME = "eval-corpus"
EXPECTED_COUNTS = {"single": 20, "multi": 20, "unanswerable": 10}


class ValidationError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_chunk_map(database_url: str) -> dict[int, tuple[str, str]]:
    sql = """
        SELECT c.id, d.title, c.content
        FROM chunk c
        JOIN document d ON d.id = c.doc_id
        JOIN kb k ON k.id = d.kb_id
        WHERE k.name = %s
    """
    with psycopg.connect(database_url, connect_timeout=5) as conn:
        rows = list(conn.execute(sql, (KB_NAME,)))
    if not rows:
        raise ValidationError(f"no chunks found for kb name={KB_NAME}, run seed_eval_kb.py first")
    return {chunk_id: (title, content) for chunk_id, title, content in rows}


def validate_questions(
    questions: list[dict],
    spec: list[dict],
    chunk_map: dict[int, tuple[str, str]],
) -> None:
    if len(questions) != 50:
        raise ValidationError(f"expected 50 questions, got {len(questions)}")
    ids = [row["id"] for row in questions]
    if len(set(ids)) != len(ids):
        raise ValidationError("duplicate question ids")

    counts = Counter(row["category"] for row in questions)
    if dict(counts) != EXPECTED_COUNTS:
        raise ValidationError(f"category counts mismatch: {dict(counts)}")

    spec_by_id = {row["id"]: row for row in spec}
    if set(spec_by_id) != set(ids):
        raise ValidationError("questions.jsonl ids do not match questions_spec.jsonl")

    for row in questions:
        spec_row = spec_by_id[row["id"]]
        gold_ids = row["gold_chunk_ids"]
        if row["category"] == "single":
            if len(gold_ids) != 1:
                raise ValidationError(f"{row['id']}: single must have exactly 1 gold chunk")
        elif row["category"] == "multi":
            if len(gold_ids) < 2 or len(set(gold_ids)) != len(gold_ids):
                raise ValidationError(f"{row['id']}: multi needs >=2 distinct gold chunks")
            if len(row.get("gold_entities", [])) < 2:
                raise ValidationError(f"{row['id']}: multi needs gold_entities")
        else:
            if gold_ids:
                raise ValidationError(f"{row['id']}: unanswerable must have no gold chunk")

        if row["category"] == "unanswerable":
            continue

        spec_gold = spec_row.get("gold", [])
        if len(spec_gold) != len(gold_ids):
            raise ValidationError(f"{row['id']}: gold length differs from spec")
        for gold, chunk_id in zip(spec_gold, gold_ids, strict=True):
            if chunk_id not in chunk_map:
                raise ValidationError(f"{row['id']}: chunk id {chunk_id} not in {KB_NAME}")
            title, content = chunk_map[chunk_id]
            if title != gold["doc"]:
                raise ValidationError(
                    f"{row['id']}: chunk {chunk_id} belongs to {title}, expected {gold['doc']}"
                )
            if gold["evidence"] not in content:
                raise ValidationError(
                    f"{row['id']}: evidence not in chunk {chunk_id}: {gold['evidence']!r}"
                )


def main() -> int:
    questions = read_jsonl(EVAL_DIR / "questions.jsonl")
    spec = read_jsonl(EVAL_DIR / "questions_spec.jsonl")
    try:
        chunk_map = load_chunk_map(get_settings().database_url.get_secret_value())
        validate_questions(questions, spec, chunk_map)
    except ValidationError as exc:
        print(f"[validate] FAIL: {exc}")
        return 1

    counts = Counter(row["category"] for row in questions)
    gold_ids = {cid for row in questions for cid in row["gold_chunk_ids"]}
    print(
        f"[counts] single={counts['single']} multi={counts['multi']} "
        f"unanswerable={counts['unanswerable']}"
    )
    print(f"[gold] chunks={len(gold_ids)} all_exist=True")
    print("PASS: 50 questions valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
