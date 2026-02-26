"""Configuration management."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Application configuration loaded from environment and config file."""

    model_config = SettingsConfigDict(
        env_prefix="VIDEO_AUDIO_EXTRACTION_",
        env_file=".env",
        case_sensitive=False,
    )

    # Application settings
    debug: bool = Field(default=False, description="Enable debug mode")
    config_path: Path = Field(
        default=Path.home() / ".video-audio-extraction" / "config.toml",
        description="Path to config file",
    )

    # Transcription settings
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto",
        description="Device for whisper inference (auto, cuda, cpu)",
    )
    compute_type: str = Field(
        default="float16",
        description="Compute type for whisper model",
    )
    default_model: str = Field(
        default="base",
        description="Default whisper model size (tiny, base, small, medium, large-v3)",
    )
    beam_size: int = Field(
        default=5,
        description="Beam size for transcription decoding",
    )
    vad_filter: bool = Field(
        default=True,
        description="Enable voice activity detection filter",
    )

    # Audio settings
    audio_format: Literal["mp3", "wav", "opus"] = Field(
        default="mp3",
        description="Audio format for extraction (mp3, wav, opus)",
    )

    # External tool paths (auto-detected if not set)
    ffmpeg_location: str | None = Field(
        default=None,
        description="Path to ffmpeg binary; auto-detected via shutil.which if not set",
    )
    cuda_lib_path: str | None = Field(
        default=None,
        description="Path to CUDA libraries; auto-detected from Ollama path if not set",
    )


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
