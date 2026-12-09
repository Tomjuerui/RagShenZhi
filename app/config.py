from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent  # 仓库根目录，避免受启动时工作目录影响


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",  # 只认仓库根的 .env，不依赖 CWD
        env_file_encoding="utf-8",
        case_sensitive=False,  # DATABASE_URL 与 database_url 等价
        extra="ignore",  # 忽略尚未消费的变量，避免后续卡新增变量时启动失败
    )

    app_env: str = "dev"  # dev/test/prod，T1.1 用于日志格式
    log_level: str = "INFO"  # T1.1 用于日志级别

    database_url: SecretStr = SecretStr(  # 含口令，T0.3 建引擎时 get_secret_value()
        "postgresql://postgres:postgres@localhost:5432/rag"
    )
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("password")

    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512

    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: SecretStr = SecretStr("")  # 空表示未配置，不阻塞空应用启动
    llm_model: str = "glm-5.1"
    llm_timeout: int = 60
    llm_reasoning_effort: str = ""
    vlm_base_url: str = "http://127.0.0.1:8080/v1"
    vlm_api_key: SecretStr = SecretStr("")
    vlm_model: str = ""
    vlm_timeout: int = 60
    large_table_rows: int = 500
    large_table_chars: int = 20000
    large_table_sample_rows: int = 5


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
