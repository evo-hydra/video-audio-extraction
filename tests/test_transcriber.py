"""Tests for transcriber module."""

from unittest.mock import patch

from video_audio_extraction.transcriber import resolve_device


def test_resolve_device_explicit_cuda() -> None:
    """Test that explicit 'cuda' is returned as-is."""
    assert resolve_device("cuda") == "cuda"


def test_resolve_device_explicit_cpu() -> None:
    """Test that explicit 'cpu' is returned as-is."""
    assert resolve_device("cpu") == "cpu"


@patch("video_audio_extraction.transcriber.ctypes")
def test_resolve_device_auto_falls_back_to_cpu(mock_ctypes) -> None:
    """Test that 'auto' falls back to 'cpu' when no CUDA is available."""
    mock_ctypes.CDLL.side_effect = OSError("no CUDA")
    # Also ensure torch import fails so we hit the ctypes path
    with patch.dict("sys.modules", {"torch": None}):
        with patch("builtins.__import__", side_effect=ImportError):
            result = resolve_device("auto")
    # When both torch and ctypes.CDLL fail, should return "cpu"
    assert result == "cpu"
