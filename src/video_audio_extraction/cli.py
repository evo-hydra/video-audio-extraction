"""Main CLI application."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from video_audio_extraction import __version__
from video_audio_extraction.config import get_config
from video_audio_extraction.transcriber import format_as_markdown, transcribe_audio

app = typer.Typer(
    name="video-audio-extraction",
    help="Transcribe YouTube videos to markdown",
    add_completion=True,
)
console = Console()


def _resolve_ffmpeg_location() -> str:
    """Resolve ffmpeg location from config or PATH."""
    config = get_config()
    if config.ffmpeg_location:
        return config.ffmpeg_location
    found = shutil.which("ffmpeg")
    if found:
        return found
    return "ffmpeg"  # let it fail with a clear error if not found


def get_yt_dlp_base_args() -> list[str]:
    """Get base yt-dlp arguments for YouTube compatibility."""
    return [
        sys.executable,
        "-m",
        "yt_dlp",
        "--extractor-args",
        "youtube:player_client=android",
        "--ffmpeg-location",
        _resolve_ffmpeg_location(),
        "--no-warnings",
    ]


def get_video_title(url: str) -> str:
    """Get the video title using yt-dlp."""
    cmd = get_yt_dlp_base_args() + ["--get-title", url]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout.strip()
    return "Untitled Video"


def sanitize_filename(title: str) -> str:
    """Convert title to a safe filename."""
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)
    return safe.strip().replace(" ", "_")[:100]


def download_audio(url: str, output_path: Path, audio_format: str) -> Path:
    """
    Download and extract audio from a URL.

    Args:
        url: Video URL to download
        output_path: Path for the output audio file
        audio_format: Audio format (mp3, wav, opus)

    Returns:
        Path to the actual downloaded audio file

    Raises:
        typer.Exit: If download fails or audio file not found
    """
    cmd = get_yt_dlp_base_args() + [
        "--extract-audio",
        "--audio-format",
        audio_format,
        "--audio-quality",
        "0",
        "-o",
        str(output_path),
        url,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        console.print(f"[bold red]Error downloading:[/bold red] {result.stderr}")
        raise typer.Exit(1)

    # Find the actual audio file (yt-dlp may add extension)
    actual_audio = list(output_path.parent.glob("audio.*"))
    if not actual_audio:
        console.print("[bold red]Error:[/bold red] Audio file not found")
        raise typer.Exit(1)

    return actual_audio[0]


@app.command()
def transcribe(
    url: str = typer.Argument(..., help="YouTube URL to transcribe"),
    output: Path = typer.Option(
        Path.cwd(),
        "--output",
        "-o",
        help="Output directory for the transcript",
    ),
    model: str = typer.Option(
        None,
        "--model",
        "-m",
        help="Whisper model size (tiny, base, small, medium, large-v3)",
    ),
    device: str = typer.Option(
        None,
        "--device",
        "-d",
        help="Device for inference (auto, cuda, cpu)",
    ),
    audio_format: str = typer.Option(
        None,
        "--audio-format",
        "-f",
        help="Audio format for extraction (mp3, wav, opus)",
    ),
    keep_audio: bool = typer.Option(
        False,
        "--keep-audio",
        "-k",
        help="Keep the extracted audio file",
    ),
) -> None:
    """
    Transcribe a YouTube video to markdown.

    Downloads the video, extracts audio, transcribes it, and saves as .md file.

    Example:
        video-audio-extraction transcribe "https://youtube.com/watch?v=..."
    """
    config = get_config()
    model = model or config.default_model
    device = device or config.device
    audio_format = audio_format or config.audio_format

    output.mkdir(parents=True, exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("Fetching video info...", total=None)
        title = get_video_title(url)
        console.print(f"[bold]Video:[/bold] {title}")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / f"audio.{audio_format}"

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Downloading and extracting audio...", total=None)
            audio_file = download_audio(url, audio_path, audio_format)

        cuda_lib_path = Path(config.cuda_lib_path) if config.cuda_lib_path else None

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(
                f"Transcribing with {model} model (this may take a while)...", total=None
            )
            transcript = transcribe_audio(
                audio_file,
                model_size=model,
                device=device,
                compute_type=config.compute_type,
                cuda_lib_path=cuda_lib_path,
                beam_size=config.beam_size,
                vad_filter=config.vad_filter,
            )

        # Save as markdown
        safe_name = sanitize_filename(title)
        md_path = output / f"{safe_name}.md"
        md_content = format_as_markdown(title, transcript, url)
        md_path.write_text(md_content)

        # Optionally keep audio
        if keep_audio:
            final_audio = output / f"{safe_name}.{audio_format}"
            audio_file.rename(final_audio)
            console.print(f"[bold green]✓[/bold green] Audio saved: {final_audio}")

    console.print(f"[bold green]✓[/bold green] Transcript saved: {md_path}")


@app.command()
def version() -> None:
    """Show version information."""
    console.print(f"video-audio-extraction version [bold]{__version__}[/bold]")


@app.callback()
def main() -> None:
    """
    video-audio-extraction - Transcribe YouTube videos to markdown

    Run: video-audio-extraction transcribe "URL"
    """
    pass


if __name__ == "__main__":
    app()
