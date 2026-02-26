"""Audio transcription using faster-whisper."""

import ctypes
from pathlib import Path

DEFAULT_CUDA_LIB_PATH = Path("/usr/local/lib/ollama/cuda_v12")
CUDA_LIBS = ["libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"]


def _preload_cuda_libs(cuda_lib_path: Path) -> None:
    """Pre-load CUDA libraries so faster-whisper can find them."""
    if not cuda_lib_path.is_dir():
        return
    for lib_name in CUDA_LIBS:
        lib_file = cuda_lib_path / lib_name
        if lib_file.exists():
            ctypes.CDLL(str(lib_file), mode=ctypes.RTLD_GLOBAL)


def resolve_device(device: str) -> str:
    """Resolve 'auto' device to 'cuda' or 'cpu' based on availability."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        pass
    try:
        ctypes.CDLL("libcudart.so")
        return "cuda"
    except OSError:
        return "cpu"


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "float16",
    cuda_lib_path: Path | None = None,
    beam_size: int = 5,
    vad_filter: bool = True,
) -> str:
    """
    Transcribe an audio file using faster-whisper.

    Args:
        audio_path: Path to the audio file
        model_size: Whisper model size (tiny, base, small, medium, large-v3)
        language: Language code (e.g., 'en'). Auto-detected if None.
        device: Device to use (auto, cuda, cpu)
        compute_type: Compute type for the model (float16, int8, etc.)
        cuda_lib_path: Path to CUDA libraries. Uses default Ollama path if None.
        beam_size: Beam size for decoding.
        vad_filter: Enable voice activity detection filter.

    Returns:
        Full transcript text
    """
    resolved_device = resolve_device(device)

    if resolved_device == "cuda":
        _preload_cuda_libs(cuda_lib_path or DEFAULT_CUDA_LIB_PATH)

    # Import after potential CUDA lib preloading
    from faster_whisper import WhisperModel

    # float16 is not supported on CPU
    effective_compute_type = "int8" if resolved_device == "cpu" else compute_type

    model = WhisperModel(model_size, device=resolved_device, compute_type=effective_compute_type)

    segments, _info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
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
