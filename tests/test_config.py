"""Tests for configuration management."""

import pytest
from pydantic import ValidationError

from video_audio_extraction.config import AppConfig, get_config, reload_config


def test_get_config() -> None:
    """Test getting configuration."""
    config = get_config()
    assert config is not None
    assert hasattr(config, "debug")
    assert hasattr(config, "config_path")


def test_config_defaults() -> None:
    """Test that config has correct default values for project-specific fields."""
    config = AppConfig()
    assert config.device == "auto"
    assert config.compute_type == "float16"
    assert config.default_model == "base"
    assert config.audio_format == "mp3"
    assert config.beam_size == 5
    assert config.vad_filter is True
    assert config.ffmpeg_location is None
    assert config.cuda_lib_path is None


def test_config_rejects_invalid_device() -> None:
    """Test that invalid device values are rejected."""
    with pytest.raises(ValidationError, match="device"):
        AppConfig(device="tpu")


def test_config_rejects_invalid_audio_format() -> None:
    """Test that invalid audio format values are rejected."""
    with pytest.raises(ValidationError, match="audio_format"):
        AppConfig(audio_format="flac")


def test_config_singleton() -> None:
    """Test that get_config returns same instance."""
    config1 = get_config()
    config2 = get_config()
    assert config1 is config2


def test_reload_config() -> None:
    """Test reloading configuration."""
    config1 = get_config()
    config2 = reload_config()
    assert config1 is not config2
    assert config1.debug == config2.debug
