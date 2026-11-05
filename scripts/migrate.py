import psycopg

from app.config import BASE_DIR, get_settings

MIGRATIONS_DIR = BASE_DIR / "migrations"
SCHEMA_MIGRATIONS_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version    TEXT PRIMARY KEY,
  applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def apply_migrations(database_url: str) -> list[str]:
    applied_now: list[str] = []
    with psycopg.connect(database_url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(SCHEMA_MIGRATIONS_DDL)
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            version = path.stem
            if version in applied:
                continue
            sql = path.read_text(encoding="utf-8")
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)",
                    (version,),
                )
            applied_now.append(version)
    return applied_now


def main() -> int:
    try:
        applied = apply_migrations(get_settings().database_url.get_secret_value())
    except psycopg.OperationalError as exc:
        print(f"database connection failed: {exc}")
        return 1
    if applied:
        print("applied:", ", ".join(applied))
    else:
        print("no pending migrations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
