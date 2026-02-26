"""Tests for transcriber module."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from video_audio_extraction.transcriber import resolve_device, transcribe_audio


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
    with patch.dict("sys.modules", {"torch": None}):
        with patch("builtins.__import__", side_effect=ImportError):
            result = resolve_device("auto")
    assert result == "cpu"


@patch("video_audio_extraction.transcriber.WhisperModel", create=True)
@patch("video_audio_extraction.transcriber.resolve_device", return_value="cpu")
def test_transcribe_audio_wiring(mock_resolve, mock_whisper_cls) -> None:
    """Test that transcribe_audio passes parameters correctly to WhisperModel."""
    mock_model = MagicMock()
    mock_segment = MagicMock()
    mock_segment.text = " hello world "
    mock_model.transcribe.return_value = ([mock_segment], MagicMock())
    mock_whisper_cls.return_value = mock_model

    # Patch the local import inside transcribe_audio
    with patch.dict("sys.modules", {"faster_whisper": MagicMock(WhisperModel=mock_whisper_cls)}):
        result = transcribe_audio(
            Path("/tmp/test.mp3"),
            model_size="tiny",
            device="cpu",
            compute_type="float16",
            beam_size=3,
            vad_filter=False,
        )

    mock_whisper_cls.assert_called_once_with("tiny", device="cpu", compute_type="int8")
    mock_model.transcribe.assert_called_once_with(
        "/tmp/test.mp3",
        language=None,
        beam_size=3,
        vad_filter=False,
    )
    assert result == "hello world"


@patch("video_audio_extraction.transcriber.WhisperModel", create=True)
@patch("video_audio_extraction.transcriber.resolve_device", return_value="cuda")
@patch("video_audio_extraction.transcriber._preload_cuda_libs")
def test_transcribe_audio_cuda_preloads(mock_preload, mock_resolve, mock_whisper_cls) -> None:
    """Test that CUDA device triggers library preloading."""
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([], MagicMock())
    mock_whisper_cls.return_value = mock_model

    with patch.dict("sys.modules", {"faster_whisper": MagicMock(WhisperModel=mock_whisper_cls)}):
        transcribe_audio(Path("/tmp/test.mp3"), device="cuda")

    mock_preload.assert_called_once()
    mock_whisper_cls.assert_called_once_with("base", device="cuda", compute_type="float16")
