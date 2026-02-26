# video_audio_extraction

Transcribe YouTube videos to markdown using [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Installation

```bash
git clone <repository-url>
cd video_audio_extraction
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Transcribe a YouTube video (saves .md file in current directory)
video-audio-extraction transcribe "https://youtube.com/watch?v=..."

# Use a larger model for better accuracy
video-audio-extraction transcribe "https://youtube.com/watch?v=..." -m medium

# Save to a specific directory
video-audio-extraction transcribe "https://youtube.com/watch?v=..." -o ~/transcripts

# Keep the extracted audio file
video-audio-extraction transcribe "https://youtube.com/watch?v=..." -k

# Show version
video-audio-extraction version
```

### Options

| Option | Description |
|--------|-------------|
| `-m`, `--model` | Whisper model size: `tiny`, `base` (default), `small`, `medium`, `large-v3` |
| `-o`, `--output` | Output directory (default: current directory) |
| `-k`, `--keep-audio` | Keep the extracted MP3 audio file |

## Requirements

- Python 3.11+
- ffmpeg (`sudo apt install ffmpeg` or `brew install ffmpeg`)
- CUDA GPU recommended for faster transcription (CPU fallback works but is slower)

## Development

```bash
pip install -e .[dev]
pytest
ruff check src/
```

## License

MIT
