"""Tests for CLI commands."""

from unittest.mock import patch

from typer.testing import CliRunner

from video_audio_extraction.cli import app

runner = CliRunner()


def test_version() -> None:
    """Test version command."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "version" in result.stdout.lower()


def test_help() -> None:
    """Test help output."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "transcribe" in result.stdout.lower()


def test_transcribe_help_shows_new_options() -> None:
    """Test that transcribe --help shows device and audio-format options."""
    result = runner.invoke(app, ["transcribe", "--help"])
    assert result.exit_code == 0
    assert "--device" in result.stdout
    assert "--audio-format" in result.stdout


def test_transcribe_missing_url() -> None:
    """Test transcribe command fails without URL."""
    result = runner.invoke(app, ["transcribe"])
    assert result.exit_code != 0


@patch("video_audio_extraction.cli.get_video_title")
def test_transcribe_download_failure(mock_title) -> None:
    """Test transcribe handles download failure gracefully."""
    mock_title.return_value = "Test Video"
    result = runner.invoke(app, ["transcribe", "https://youtube.com/watch?v=fake"])
    assert result.exit_code != 0
