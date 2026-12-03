"""Frames of an uploaded video, laid out like the dataset's `interval_1_number_5` frames: up to 5 frames, one
second apart, from the start (an assumption about that layout)."""
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

TIMEOUT_S = 60


class VideoError(Exception):
    """No frame could be taken from the file."""


def extract_frames(path: str, n: int = 5) -> list[Image.Image]:
    """The first `n` frames at 1 frame per second; the first frame alone if that yields none (a video shorter than
    a second). A partly broken video gives the frames that could be decoded."""
    with tempfile.TemporaryDirectory() as out:
        frames = (_ffmpeg(path, out, ["-vf", "fps=1", "-frames:v", str(n)])
                  or _ffmpeg(path, out, ["-frames:v", "1"]))
    if not frames:
        raise VideoError("could not read any frame from this video")
    return frames


def _ffmpeg(path: str, out: str, options: list[str]) -> list[Image.Image]:
    # The upload is untrusted: only local files may be opened, so a playlist cannot make ffmpeg fetch URLs.
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-protocol_whitelist", "file", "-i", f"file:{path}",
               *options, str(Path(out) / "%03d.png")]
    try:
        subprocess.run(command, capture_output=True, timeout=TIMEOUT_S, check=False)  # judged by the frames written
    except FileNotFoundError as e:
        raise VideoError("ffmpeg is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise VideoError("reading this video took too long") from e
    try:
        return [_load(p) for p in sorted(Path(out).glob("*.png"))]
    except (OSError, Image.DecompressionBombError) as e:  # the frame size comes from the untrusted video
        raise VideoError("a frame of this video is broken or too large to load") from e


def _load(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")
