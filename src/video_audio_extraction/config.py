"""Configuration management."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Application configuration loaded from environment and config file."""

    model_config = SettingsConfigDict(
        env_prefix="{{project_slug|upper}}_",
        env_file=".env",
        case_sensitive=False,
    )

    # Application settings
    debug: bool = Field(default=False, description="Enable debug mode")
    config_path: Path = Field(
        default=Path.home() / ".video-audio-extraction" / "config.toml",
        description="Path to config file",
    )

    # Example settings - customize as needed
    output_format: str = Field(default="text", description="Output format (text, json, yaml)")
    max_items: int = Field(default=100, description="Maximum items to process")


_config: AppConfig | None = None


def get_config() -> AppConfig:
    """
    Get application configuration.

    Returns cached config after first call.
    """
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def reload_config() -> AppConfig:
    """Force reload configuration from sources."""
    global _config
    _config = None
    return get_config()
