"""Local image loading, validation, and lightweight preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
DEFAULT_MAX_DIMENSION = 2048
DEFAULT_MAX_PIXELS = 40_000_000


class ImageProcessingError(ValueError):
    """Base error for an image that cannot be prepared for processing."""


class UnsupportedImageFormatError(ImageProcessingError):
    """Raised when an image is valid but is not JPEG, PNG, or WebP."""


class InvalidImageError(ImageProcessingError):
    """Raised when a supported image is corrupt or cannot be decoded."""


class ImageTooLargeError(ImageProcessingError):
    """Raised when decoding an image would exceed the configured pixel budget."""


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    """An RGB Pillow image and JSON-friendly source/preprocessing metadata.

    ``image`` is detached from the source file and ready for future OCR or
    vision processing. Metadata records raw on-disk dimensions separately
    from EXIF-oriented and final processed dimensions.
    """

    image: Image.Image
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    original_path: str
    image_format: str
    metadata: dict[str, Any]

    @property
    def processed_image(self) -> Image.Image:
        """Alias that makes the returned image's role explicit."""
        return self.image

    @property
    def size(self) -> tuple[int, int]:
        """The processed image size as ``(width, height)``."""
        return self.image.size


def _validate_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def load_image(
    image_path: str | PathLike[str],
    *,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> ProcessedImage:
    """Load and normalize a local JPEG, PNG, or WebP image.

    The image is fully decoded while its file is open, corrected for EXIF
    orientation, bounded to ``max_dimension`` on its longest side, and
    returned in RGB mode. Files above ``max_pixels`` are rejected before
    full decoding to limit memory use. ``max_pixels`` can be raised by a
    caller with a known memory budget.

    Args:
        image_path: Path to a local image file.
        max_dimension: Maximum output width or height; defaults to 2048.
        max_pixels: Maximum raw decoded pixels; defaults to 40 million.

    Raises:
        TypeError: If ``image_path`` is not path-like.
        ValueError: If a size limit is invalid or the image is unsupported,
            corrupt, unreadable, or exceeds the pixel budget.
        FileNotFoundError: If the given path does not exist.
    """
    _validate_positive_integer(max_dimension, "max_dimension")
    _validate_positive_integer(max_pixels, "max_pixels")

    if not isinstance(image_path, (str, PathLike)):
        raise TypeError("image_path must be a string or path-like value")
    raw_path = str(image_path)
    if not raw_path.strip():
        raise ValueError("image_path must not be empty")
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"image file does not exist: {path}")
    if not path.is_file():
        raise InvalidImageError(f"image path is not a regular file: {path}")

    resolved_path = str(path.resolve())
    try:
        with Image.open(path) as source:
            image_format = (source.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                allowed = ", ".join(sorted(SUPPORTED_FORMATS))
                actual = image_format or "unknown"
                raise UnsupportedImageFormatError(
                    f"unsupported image format {actual}; expected one of: {allowed}"
                )

            original_width, original_height = source.size
            orientation = source.getexif().get(274)
            if orientation in {5, 6, 7, 8}:
                oriented_width, oriented_height = original_height, original_width
            else:
                oriented_width, oriented_height = original_width, original_height
            pixel_count = original_width * original_height
            if pixel_count > max_pixels:
                raise ImageTooLargeError(
                    f"image has {pixel_count:,} pixels, exceeding the configured limit "
                    f"of {max_pixels:,}"
                )

            # JPEG can be decoded at a reduced native resolution, avoiding a
            # full-resolution intermediate for many large camera images.
            if image_format == "JPEG":
                source.draft("RGB", (max_dimension, max_dimension))
            source.load()

            oriented = ImageOps.exif_transpose(source)
            if max(oriented.size) > max_dimension:
                oriented.thumbnail(
                    (max_dimension, max_dimension),
                    resample=Image.Resampling.LANCZOS,
                    reducing_gap=3.0,
                )
            rgb_image = oriented if oriented.mode == "RGB" else oriented.convert("RGB")

        metadata = {
            "original_path": resolved_path,
            "image_format": image_format,
            "exif_orientation": orientation,
            "orientation_corrected": orientation not in (None, 1),
            "original_dimensions": {"width": original_width, "height": original_height},
            "oriented_dimensions": {"width": oriented_width, "height": oriented_height},
            "processed_dimensions": {"width": rgb_image.width, "height": rgb_image.height},
            "resized": rgb_image.size != (oriented_width, oriented_height),
            "max_dimension": max_dimension,
            "max_pixels": max_pixels,
            "resampling": "LANCZOS" if rgb_image.size != (oriented_width, oriented_height) else None,
            "color_mode": "RGB",
        }
        return ProcessedImage(
            image=rgb_image,
            original_width=original_width,
            original_height=original_height,
            processed_width=rgb_image.width,
            processed_height=rgb_image.height,
            original_path=resolved_path,
            image_format=image_format,
            metadata=metadata,
        )
    except (UnsupportedImageFormatError, ImageTooLargeError):
        raise
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError(f"could not read image file {resolved_path}: {exc}") from exc
