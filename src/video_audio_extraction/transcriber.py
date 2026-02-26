"""Audio transcription using faster-whisper."""

import ctypes
import os
from pathlib import Path

# Pre-load CUDA libraries from Ollama before importing faster-whisper
cuda_lib_path = "/usr/local/lib/ollama/cuda_v12"
if os.path.exists(cuda_lib_path):
    for lib in ["libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"]:
        lib_path = os.path.join(cuda_lib_path, lib)
        if os.path.exists(lib_path):
            ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)

from faster_whisper import WhisperModel  # noqa: E402


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
) -> str:
    """
    Transcribe an audio file using faster-whisper.

    Args:
        audio_path: Path to the audio file
        model_size: Whisper model size (tiny, base, small, medium, large-v3)
        language: Language code (e.g., 'en'). Auto-detected if None.

    Returns:
        Full transcript text
    """
    model = WhisperModel(model_size, device="cuda", compute_type="float16")

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        vad_filter=True,
    )

    transcript_parts = []
    for segment in segments:
        transcript_parts.append(segment.text.strip())

    return " ".join(transcript_parts)


def format_as_markdown(title: str, transcript: str, url: str) -> str:
    """Format transcript as a markdown document."""
    return f"""# {title}

**Source:** {url}

---

## Transcript

{transcript}
"""
