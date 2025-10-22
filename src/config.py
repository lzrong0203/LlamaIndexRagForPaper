"""Configuration management for the RAG system."""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field(default="gpt-4-turbo-preview", description="OpenAI model name")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )

    # Alternative LLM Providers
    anthropic_api_key: Optional[str] = Field(default=None, description="Anthropic API key")
    cohere_api_key: Optional[str] = Field(default=None, description="Cohere API key")

    # Vector Store Configuration
    vector_store_type: str = Field(default="chroma", description="Vector store type")
    vector_store_path: Path = Field(
        default=Path("./storage/vector_store"), description="Vector store path"
    )
    collection_name: str = Field(
        default="paper_collection", description="Vector store collection name"
    )

    # Index Storage
    index_storage_path: Path = Field(
        default=Path("./storage/index"), description="Index storage path"
    )

    # Document Processing
    chunk_size: int = Field(default=1024, description="Document chunk size")
    chunk_overlap: int = Field(default=200, description="Document chunk overlap")

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_reload: bool = Field(default=False, description="API auto-reload")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")
    log_file: Optional[Path] = Field(default=None, description="Log file path")

    # Application Settings
    app_name: str = Field(default="LlamaIndex RAG for Papers", description="Application name")
    app_version: str = Field(default="0.1.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")

    def model_post_init(self, __context) -> None:
        """Create necessary directories after initialization."""
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        self.index_storage_path.mkdir(parents=True, exist_ok=True)
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
