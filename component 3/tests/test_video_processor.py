from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
from PIL import Image

from backend.processors.video_processor import (
    InvalidVideoError,
    UnsupportedVideoFormatError,
    VideoTooLargeError,
    extract_video_frames,
    load_video,
)


def make_video(path: Path, *, frame_count: int = 10, size=(32, 24)) -> Path:
    """Write a small MPEG-4 fixture with PyAV."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            image = Image.new("RGB", size, (index * 20, 30, 80))
            frame = av.VideoFrame.from_image(image)
            frame.pts = index
            frame.time_base = Fraction(1, 5)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def video_path(tmp_path):
    return make_video(tmp_path / "sample.mp4")


def test_load_video_extracts_metadata_and_absolute_path(video_path):
    video = load_video(video_path)

    assert video.original_path == str(video_path.resolve())
    assert video.video_format
    assert video.video_codec == "mpeg4"
    assert video.duration == pytest.approx(2.0, abs=0.25)
    assert video.fps == pytest.approx(5.0)
    assert video.frame_count == 10
    assert (video.width, video.height) == (32, 24)
    assert video.metadata["container_format"] == video.video_format


def test_accepts_pathlike_values(video_path):
    assert load_video(video_path).original_path == str(video_path.resolve())


def test_missing_empty_directory_and_unsupported_inputs(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        load_video("  ")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_video(tmp_path / "missing.mp4")
    with pytest.raises(InvalidVideoError, match="not a regular file"):
        load_video(tmp_path)
    unsupported = tmp_path / "clip.gif"
    unsupported.write_bytes(b"not a video")
    with pytest.raises(UnsupportedVideoFormatError):
        load_video(unsupported)


def test_rejects_corrupt_video(video_path):
    video_path.write_bytes(b"corrupt video data")
    with pytest.raises(InvalidVideoError, match="could not read video file"):
        load_video(video_path)


class FakeContainer:
    def __init__(self, streams):
        self.streams = streams
        self.format = SimpleNamespace(name="fake")
        self.duration = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def decode(self, _stream):
        return iter(())


def test_rejects_container_without_video_stream(tmp_path, monkeypatch):
    path = tmp_path / "audio-only.mp4"
    path.touch()
    monkeypatch.setattr(
        av,
        "open",
        lambda *_args, **_kwargs: FakeContainer(SimpleNamespace(video=[])),
    )

    with pytest.raises(InvalidVideoError, match="no video stream"):
        load_video(path)


def test_rejects_video_stream_without_decodable_frames(tmp_path, monkeypatch):
    path = tmp_path / "empty-video.mp4"
    path.touch()
    stream = SimpleNamespace(
        codec_context=SimpleNamespace(width=32, height=24, name="fake", format=None),
        duration=None,
        time_base=Fraction(1, 5),
        average_rate=Fraction(5, 1),
        base_rate=None,
        guessed_rate=None,
        frames=0,
    )
    monkeypatch.setattr(
        av,
        "open",
        lambda *_args, **_kwargs: FakeContainer(SimpleNamespace(video=[stream])),
    )

    with pytest.raises(InvalidVideoError, match="no decodable frames"):
        load_video(path)


def test_rejects_video_over_configured_pixel_limit(video_path):
    with pytest.raises(VideoTooLargeError, match="configured limit"):
        load_video(video_path, max_pixels=100)


@pytest.mark.parametrize("extension", ["mov", "avi", "mkv", "webm"])
def test_accepts_all_supported_extensions(video_path, tmp_path, extension):
    path = tmp_path / f"sample.{extension}"
    path.write_bytes(video_path.read_bytes())

    assert load_video(path).video_codec == "mpeg4"


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_max_pixels_must_be_positive_integer(video_path, limit):
    with pytest.raises(ValueError, match="positive integer"):
        load_video(video_path, max_pixels=limit)


def test_samples_rgb_frames_at_regular_intervals(video_path):
    video = load_video(video_path)

    frames = extract_video_frames(video, frame_interval=0.8, max_frames=3)

    assert len(frames) == 3
    assert [frame.frame_index for frame in frames] == [0, 4, 8]
    assert [frame.timestamp for frame in frames] == pytest.approx([0, 0.8, 1.6])
    assert all(frame.image.mode == "RGB" for frame in frames)
    assert all(frame.size == (32, 24) for frame in frames)


def test_frame_extraction_enforces_loaded_pixel_limit(video_path):
    video = load_video(video_path)
    limited_video = replace(video, metadata={**video.metadata, "max_pixels": 100})

    with pytest.raises(VideoTooLargeError, match="configured limit"):
        extract_video_frames(limited_video)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame_interval": 0},
        {"frame_interval": float("nan")},
        {"frame_interval": float("inf")},
        {"max_frames": 0},
        {"max_frames": True},
    ],
)
def test_sampling_limits_must_be_positive(kwargs, video_path):
    with pytest.raises(ValueError):
        extract_video_frames(load_video(video_path), **kwargs)


def test_extract_rejects_non_processed_video():
    with pytest.raises(TypeError, match="ProcessedVideo"):
        extract_video_frames("sample.mp4")


