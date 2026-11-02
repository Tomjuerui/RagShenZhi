from app.config import Settings


def test_secrets_are_masked_in_repr() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="sk-test-123",
        database_url="postgresql://user:db-pass@localhost:5432/demo",
    )
    dumped = repr(settings)
    assert "sk-test-123" not in dumped
    assert "db-pass" not in dumped
    assert settings.llm_api_key.get_secret_value() == "sk-test-123"
    assert settings.database_url.get_secret_value().endswith("/demo")


def test_env_var_overrides_dotenv(monkeypatch, tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODEL=from-dotenv\n", encoding="utf-8")

    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert Settings(_env_file=env_file).llm_model == "from-dotenv"

    monkeypatch.setenv("LLM_MODEL", "from-env")
    assert Settings(_env_file=env_file).llm_model == "from-env"
