"""Tests for configuration management."""

from video_audio_extraction.config import get_config, reload_config


def test_get_config() -> None:
    """Test getting configuration."""
    config = get_config()
    assert config is not None
    assert hasattr(config, "debug")
    assert hasattr(config, "config_path")


def test_config_singleton() -> None:
    """Test that get_config returns same instance."""
    config1 = get_config()
    config2 = get_config()
    assert config1 is config2


def test_reload_config() -> None:
    """Test reloading configuration."""
    config1 = get_config()
    config2 = reload_config()
    # Should be new instance after reload
    assert config1 is not config2
    # But should have same values (unless env changed)
    assert config1.debug == config2.debug
