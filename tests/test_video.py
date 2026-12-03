import shutil
import socket
import subprocess

import pytest
from PIL import Image

from crossmodal_guard.video import VideoError, extract_frames

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def make_video(path, seconds, source="color=c=red:s=64x64"):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"{source}:d={seconds}", str(path)],
                   check=True)


def test_unreadable_video_raises_video_error(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        extract_frames(str(p))


def test_missing_file_raises_video_error(tmp_path):
    with pytest.raises(VideoError):
        extract_frames(str(tmp_path / "absent.mp4"))


def test_missing_ffmpeg_raises_video_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(VideoError, match="ffmpeg"):
        extract_frames(str(tmp_path / "x.mp4"))


def test_ffmpeg_timeout_raises_video_error(tmp_path, monkeypatch):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 1)

    monkeypatch.setattr(subprocess, "run", slow)
    with pytest.raises(VideoError, match="too long"):
        extract_frames(str(tmp_path / "x.mp4"))


@needs_ffmpeg
@pytest.mark.parametrize("seconds,expected", [(0.4, 1), (3, 3), (9, 5)])
def test_frame_count(tmp_path, seconds, expected):
    p = tmp_path / "v.mp4"
    make_video(p, seconds)
    frames = extract_frames(str(p))
    assert len(frames) == expected
    assert all(f.mode == "RGB" and f.size == (64, 64) for f in frames)


@needs_ffmpeg
def test_frames_are_one_second_apart(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p, 4, "testsrc=s=64x64:r=10")
    frames = extract_frames(str(p), n=3)
    assert len(frames) == 3 and len({f.tobytes() for f in frames}) == 3


@needs_ffmpeg
def test_playlist_upload_does_not_reach_the_network(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.setblocking(False)
        url = f"http://127.0.0.1:{server.getsockname()[1]}/a.ts"
        p = tmp_path / "x.mp4"
        p.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{url}\n#EXT-X-ENDLIST\n")
        with pytest.raises(VideoError):
            extract_frames(str(p))
        with pytest.raises(BlockingIOError):  # nobody connected
            server.accept()


@needs_ffmpeg
def test_oversized_frames_raise_video_error(tmp_path, monkeypatch):
    make_video(tmp_path / "v.mp4", 1)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 64x64 frames are now a "decompression bomb"
    with pytest.raises(VideoError, match="frame"):
        extract_frames(str(tmp_path / "v.mp4"))


@needs_ffmpeg
def test_unloadable_frames_raise_video_error(tmp_path, monkeypatch):
    make_video(tmp_path / "v.mp4", 1)

    def broken(*args, **kwargs):
        raise OSError("image file is truncated")

    monkeypatch.setattr(Image, "open", broken)
    with pytest.raises(VideoError, match="frame"):
        extract_frames(str(tmp_path / "v.mp4"))
