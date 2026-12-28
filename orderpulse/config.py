"""Application configuration using pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """OrderPulse global configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Configuration
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model_name: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 2.5
    use_mock_llm_fallback: bool = True

    # Application Settings
    app_env: str = "development"
    log_level: str = "INFO"
    random_seed: int = 42

    # Paths
    data_raw_path: Path = Path("data/raw/orders_base.csv")
    data_processed_dir: Path = Path("data/processed")
    policies_dir: Path = Path("data/policies")
    artifacts_dir: Path = Path("artifacts")
    model_version: str = "v1"
    sqlite_db_path: Path = Path("artifacts/orderpulse.db")

    # API & Security
    rate_limit_per_minute: int = 60
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    audit_api_key: str = "dev-audit-key"
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8501"]

    # Development Mock Mode
    dev_mock_mode: bool = True
    dev_mock_non_gold_cap_inr: float = 150.0
    dev_mock_gold_cap_inr: float = 250.0


settings = Settings()
