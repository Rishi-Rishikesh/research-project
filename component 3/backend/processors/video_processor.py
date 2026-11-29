
"""Local video loading, validation, metadata extraction, and frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Any

import av
from PIL import Image


SUPPORTED_VIDEO_FORMATS = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".webm"}
)
DEFAULT_MAX_FRAMES = 30
DEFAULT_FRAME_INTERVAL = 1.0
DEFAULT_MAX_PIXELS = 40_000_000


class VideoProcessingError(ValueError):
    """Base error for a video that cannot be prepared for processing."""


class UnsupportedVideoFormatError(VideoProcessingError):
    """Raised when a video extension is not supported."""


class InvalidVideoError(VideoProcessingError):
    """Raised when a video is corrupt or cannot be decoded."""


class VideoTooLargeError(VideoProcessingError):
    """Raised when video dimensions exceed the configured pixel budget."""


@dataclass(frozen=True, slots=True)
class ExtractedVideoFrame:
    """One decoded RGB frame with its source timestamp and index."""

    image: Image.Image
    frame_index: int
    timestamp: float
    width: int
    height: int

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size


@dataclass(frozen=True, slots=True)
class ProcessedVideo:
    """Video metadata and source information."""

    original_path: str
    video_format: str
    duration: float | None
    fps: float | None
    frame_count: int | None
    width: int
    height: int
    metadata: dict[str, Any]

    @property
    def video_codec(self) -> str | None:
        """Codec name for the selected video stream, when known."""
        return self.metadata.get("video_codec")


def _validate_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_positive_number(value: float, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or value <= 0
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a positive number")


def _video_duration(
    container: av.container.InputContainer, stream: Any
) -> float | None:
    """Return duration in seconds when available."""
    if stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
        if duration > 0:
            return duration

    if container.duration is not None:
        duration = float(container.duration / av.time_base)
        if duration > 0:
            return duration

    return None


def _video_fps(stream: Any) -> float | None:
    """Return the best available frame-rate estimate."""
    rate = stream.average_rate or stream.base_rate or stream.guessed_rate
    if rate is None:
        return None

    fps = float(rate)
    return fps if fps > 0 else None


def load_video(
    video_path: str | PathLike[str],
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> ProcessedVideo:
    """Validate a local video and extract its metadata.

    Supported extensions: MP4, MOV, AVI, MKV, and WebM.

    The first video frame is decoded to detect files that open successfully
    but contain no decodable video frames. Full frame extraction is handled
    separately by ``extract_video_frames``.
    """
    _validate_positive_integer(max_pixels, "max_pixels")

    if not isinstance(video_path, (str, PathLike)):
        raise TypeError("video_path must be a string or path-like value")

    raw_path = str(video_path)
    if not raw_path.strip():
        raise ValueError("video_path must not be empty")

    path = Path(raw_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"video file does not exist: {path}")

    if not path.is_file():
        raise InvalidVideoError(f"video path is not a regular file: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_VIDEO_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_VIDEO_FORMATS))
        raise UnsupportedVideoFormatError(
            f"unsupported video extension {extension or 'unknown'}; "
            f"expected one of: {allowed}"
        )

    resolved_path = str(path.resolve())

    try:
        with av.open(resolved_path, mode="r") as container:
            video_streams = container.streams.video

            if not video_streams:
                raise InvalidVideoError("video file contains no video stream")

            stream = video_streams[0]
            width = int(stream.codec_context.width or 0)
            height = int(stream.codec_context.height or 0)

            if width < 1 or height < 1:
                raise InvalidVideoError("video has invalid frame dimensions")

            pixel_count = width * height
            if pixel_count > max_pixels:
                raise VideoTooLargeError(
                    f"video frame has {pixel_count:,} pixels, exceeding "
                    f"the configured limit of {max_pixels:,}"
                )

            duration = _video_duration(container, stream)
            fps = _video_fps(stream)
            frame_count = int(stream.frames) if stream.frames else None
            format_name = container.format.name or extension.lstrip(".")

            # Decode one frame to verify that the video contains usable data.
            first_frame = next(container.decode(stream), None)
            if first_frame is None:
                raise InvalidVideoError("video contains no decodable frames")
            decoded_pixels = int(first_frame.width) * int(first_frame.height)
            if decoded_pixels < 1:
                raise InvalidVideoError("video has invalid decoded frame dimensions")
            if decoded_pixels > max_pixels:
                raise VideoTooLargeError(
                    f"video frame has {decoded_pixels:,} pixels, exceeding "
                    f"the configured limit of {max_pixels:,}"
                )

            metadata = {
                "original_path": resolved_path,
                "extension": extension,
                "container_format": format_name,
                "video_codec": stream.codec_context.name,
                "duration_seconds": duration,
                "fps": fps,
                "frame_count": frame_count,
                "dimensions": {"width": width, "height": height},
                "resolution_pixels": pixel_count,
                "pixel_format": stream.codec_context.format.name
                if stream.codec_context.format
                else None,
                "time_base": str(stream.time_base)
                if stream.time_base
                else None,
                "max_pixels": max_pixels,
            }

        return ProcessedVideo(
            original_path=resolved_path,
            video_format=format_name,
            duration=duration,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            metadata=metadata,
        )

    except (
        UnsupportedVideoFormatError,
        VideoTooLargeError,
        InvalidVideoError,
    ):
        raise
    except FileNotFoundError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise InvalidVideoError(
            f"could not read video file {resolved_path}: {exc}"
        ) from exc


def extract_video_frames(
    video: ProcessedVideo,
    *,
    frame_interval: float = DEFAULT_FRAME_INTERVAL,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> list[ExtractedVideoFrame]:
    """Extract RGB frames at regular time intervals.

    Frames are decoded sequentially and only selected frames are retained.
    The first decodable frame is always included. Timestamps are in seconds.
    """
    _validate_positive_number(frame_interval, "frame_interval")
    _validate_positive_integer(max_frames, "max_frames")

    if not isinstance(video, ProcessedVideo):
        raise TypeError("video must be a ProcessedVideo instance")

    extracted: list[ExtractedVideoFrame] = []
    next_timestamp = 0.0
    frame_index = 0
    max_pixels = video.metadata.get("max_pixels", DEFAULT_MAX_PIXELS)
    _validate_positive_integer(max_pixels, "max_pixels")

    try:
        with av.open(video.original_path, mode="r") as container:
            video_streams = container.streams.video
            if not video_streams:
                raise InvalidVideoError("video file contains no video stream")

            stream = video_streams[0]

            for frame in container.decode(stream):
                frame_pixels = int(frame.width) * int(frame.height)
                if frame_pixels < 1:
                    raise InvalidVideoError(
                        "video has invalid decoded frame dimensions"
                    )
                if frame_pixels > max_pixels:
                    raise VideoTooLargeError(
                        f"video frame has {frame_pixels:,} pixels, exceeding "
                        f"the configured limit of {max_pixels:,}"
                    )

                if frame.pts is not None and frame.time_base is not None:
                    timestamp = float(frame.pts * frame.time_base)
                elif frame.time is not None:
                    timestamp = float(frame.time)
                elif video.fps:
                    timestamp = frame_index / video.fps
                else:
                    timestamp = 0.0

                if not extracted or timestamp >= next_timestamp:
                    rgb_image = frame.to_image().convert("RGB")

                    extracted.append(
                        ExtractedVideoFrame(
                            image=rgb_image,
                            frame_index=frame_index,
                            timestamp=max(0.0, timestamp),
                            width=rgb_image.width,
                            height=rgb_image.height,
                        )
                    )

                    next_timestamp = timestamp + frame_interval

                    if len(extracted) >= max_frames:
                        break

                frame_index += 1

    except InvalidVideoError:
        raise
    except VideoTooLargeError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise InvalidVideoError(
            f"could not extract frames from {video.original_path}: {exc}"
        ) from exc

    if not extracted:
        raise InvalidVideoError("video contains no extractable frames")

    return extracted
