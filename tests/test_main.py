"""Tests for __main__ entry point."""

from unittest.mock import patch


def test_main_entry_point() -> None:
    """Test that __main__ invokes the CLI app."""
    with patch("video_audio_extraction.cli.app") as mock_app:
        exec(  # noqa: S102
            compile(
                open("src/video_audio_extraction/__main__.py").read(),
                "__main__.py",
                "exec",
            ),
            {"__name__": "__main__"},
        )
        mock_app.assert_called_once()
