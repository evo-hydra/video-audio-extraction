"""Main CLI application."""

import subprocess
import sys
import tempfile
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from video_audio_extraction import __version__
from video_audio_extraction.transcriber import format_as_markdown, transcribe_audio

app = typer.Typer(
    name="video-audio-extraction",
    help="Transcribe YouTube videos to markdown",
    add_completion=True,
)
console = Console()


def get_yt_dlp_base_args() -> list[str]:
    """Get base yt-dlp arguments for YouTube compatibility."""
    return [
        sys.executable,
        "-m",
        "yt_dlp",
        "--extractor-args",
        "youtube:player_client=android",
        "--ffmpeg-location",
        "/usr/bin/ffmpeg",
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
        "base",
        "--model",
        "-m",
        help="Whisper model size (tiny, base, small, medium, large-v3)",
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
    output.mkdir(parents=True, exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Step 1: Get video title
        progress.add_task("Fetching video info...", total=None)
        title = get_video_title(url)
        console.print(f"[bold]Video:[/bold] {title}")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "audio.mp3"

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            # Step 2: Download and extract audio
            progress.add_task("Downloading and extracting audio...", total=None)

            cmd = get_yt_dlp_base_args() + [
                "--extract-audio",
                "--audio-format",
                "mp3",
                "--audio-quality",
                "0",
                "-o",
                str(audio_path),
                url,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                console.print(f"[bold red]Error downloading:[/bold red] {result.stderr}")
                raise typer.Exit(1)

        # Find the actual audio file (yt-dlp may add extension)
        actual_audio = list(Path(tmpdir).glob("audio.*"))
        if not actual_audio:
            console.print("[bold red]Error:[/bold red] Audio file not found")
            raise typer.Exit(1)
        audio_file = actual_audio[0]

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            # Step 3: Transcribe
            progress.add_task(
                f"Transcribing with {model} model (this may take a while)...", total=None
            )
            transcript = transcribe_audio(audio_file, model_size=model)

        # Step 4: Save as markdown
        safe_name = sanitize_filename(title)
        md_path = output / f"{safe_name}.md"
        md_content = format_as_markdown(title, transcript, url)
        md_path.write_text(md_content)

        # Optionally keep audio
        if keep_audio:
            final_audio = output / f"{safe_name}.mp3"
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
