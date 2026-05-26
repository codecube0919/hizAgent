"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for hizAgent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    max_agent_steps: int = 10
    database_url: str = "sqlite:///data/hiz_agent.db"
    log_level: str = "INFO"
    chroma_persist_dir: str = "./data/chroma"
    web_fetch_allowed_domains: str = "example.com,httpbin.org"
    trust_env_proxy: bool = True


def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
