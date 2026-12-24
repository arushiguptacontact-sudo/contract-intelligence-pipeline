from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    """The checkout when run from source; the working directory when installed as a package
    (e.g. in the container, where this file lives in site-packages)."""
    src = Path(__file__).resolve().parents[2]
    return src if (src / "pyproject.toml").exists() else Path.cwd()


ROOT = _project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llama_cloud_api_key: str = Field(default="", alias="LLAMA_CLOUD_API_KEY")

    models: str = Field(
        default="deepseek/deepseek-v4.1-flash,google/gemini-3.7-flash,anthropic/claude-sonnet-5.5",
        alias="CIQ_MODELS",
    )
    vision_model: str = Field(default="google/gemini-3.1-flash-lite", alias="CIQ_VISION_MODEL")
    max_spend_usd: float = Field(default=25.0, alias="CIQ_MAX_SPEND_USD")

    # Long documents beyond this many characters are chunked (≈ 4 chars/token).
    max_chars_per_call: int = Field(default=400_000, alias="CIQ_MAX_CHARS_PER_CALL")
    chunk_overlap_chars: int = 4_000
    max_repair_attempts: int = 2
    multimodal_max_pages: int = Field(default=60, alias="CIQ_MULTIMODAL_MAX_PAGES")
    multimodal_dpi: int = 110
    # Parse-quality gate: below this many characters per page a parse counts as unreadable.
    min_chars_per_page: int = Field(default=100, alias="CIQ_MIN_CHARS_PER_PAGE")

    data_dir: Path = Field(default=ROOT / "data", alias="CIQ_DATA_DIR")
    # Empty = data_dir/cache. Separate because a container's data folder is read-only.
    cache_path: str = Field(default="", alias="CIQ_CACHE_DIR")
    db_path: Path = Field(default=ROOT / "data" / "contractiq.duckdb", alias="CIQ_DB_PATH")

    arize_space_id: str = Field(default="", alias="ARIZE_SPACE_ID")
    arize_api_key: str = Field(default="", alias="ARIZE_API_KEY")
    arize_project_name: str = Field(default="contractiq", alias="ARIZE_PROJECT_NAME")
    phoenix_endpoint: str = Field(default="", alias="PHOENIX_COLLECTOR_ENDPOINT")

    @property
    def model_list(self) -> list[str]:
        return [m.strip() for m in self.models.split(",") if m.strip()]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        return Path(self.cache_path) if self.cache_path else self.data_dir / "cache"


@lru_cache
def get_settings() -> Settings:
    return Settings()
