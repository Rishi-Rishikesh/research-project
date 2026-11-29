from pathlib import Path

import pytest
from PIL import Image

from backend.processors.image_processor import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
    load_image,
)


def save_test_image(path: Path, image_format: str, *, size=(32, 24), mode="RGB") -> Path:
    color = (220, 30, 80, 120) if mode == "RGBA" else (220, 30, 80)
    Image.new(mode, size, color).save(path, format=image_format)
    return path


@pytest.mark.parametrize(
    "extension,image_format",
    [("jpg", "JPEG"), ("png", "PNG"), ("webp", "WEBP")],
)
def test_loads_jpeg_png_and_webp_as_rgb(tmp_path, extension, image_format):
    path = save_test_image(tmp_path / f"valid.{extension}", image_format)

    processed = load_image(path)

    assert processed.image.mode == "RGB"
    assert processed.image.size == (32, 24)
    assert processed.processed_image is processed.image
    assert (processed.original_width, processed.original_height) == (32, 24)
    assert (processed.processed_width, processed.processed_height) == (32, 24)
    assert processed.original_path == str(path.resolve())
    assert processed.image_format == image_format
    assert processed.metadata["image_format"] == image_format
    assert processed.metadata["original_path"] == str(path.resolve())
    assert processed.metadata["original_dimensions"] == {"width": 32, "height": 24}
    assert processed.metadata["processed_dimensions"] == {"width": 32, "height": 24}
    assert processed.metadata["resized"] is False


def test_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_image(tmp_path / "missing.png")


def test_corrupted_supported_image_has_clear_error(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"this is not a valid PNG")

    with pytest.raises(InvalidImageError, match="could not read image file"):
        load_image(path)


def test_rejects_unsupported_image_format(tmp_path):
    path = save_test_image(tmp_path / "unsupported.gif", "GIF")

    with pytest.raises(UnsupportedImageFormatError, match="unsupported image format GIF"):
        load_image(path)


def test_corrects_exif_orientation_and_keeps_source_dimensions(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (32, 16), "red")
    exif = image.getexif()
    exif[274] = 6  # Rotate 90 degrees clockwise for display.
    image.save(path, format="JPEG", exif=exif)

    processed = load_image(path)

    assert processed.image.size == (16, 32)
    assert processed.metadata["original_dimensions"] == {"width": 32, "height": 16}
    assert processed.metadata["oriented_dimensions"] == {"width": 16, "height": 32}
    assert processed.metadata["processed_dimensions"] == {"width": 16, "height": 32}


def test_resizes_large_image_to_configured_dimension(tmp_path):
    path = save_test_image(tmp_path / "large.png", "PNG", size=(600, 300))

    processed = load_image(path, max_dimension=120)

    assert processed.image.size == (120, 60)
    assert processed.metadata["resized"] is True
    assert processed.metadata["resampling"] == "LANCZOS"


def test_default_maximum_dimension_is_2048(tmp_path):
    path = save_test_image(tmp_path / "default-large.png", "PNG", size=(3000, 1000))

    processed = load_image(path)

    assert processed.size == (2048, 683)
    assert (processed.original_width, processed.original_height) == (3000, 1000)
    assert (processed.processed_width, processed.processed_height) == (2048, 683)
    assert processed.metadata["max_dimension"] == 2048


def test_resize_preserves_aspect_ratio(tmp_path):
    path = save_test_image(tmp_path / "wide.webp", "WEBP", size=(600, 301))

    processed = load_image(path, max_dimension=100)

    assert max(processed.image.size) == 100
    assert processed.image.width / processed.image.height == pytest.approx(600 / 301, rel=0.015)


def test_converts_alpha_channel_to_rgb(tmp_path):
    path = save_test_image(tmp_path / "alpha.png", "PNG", mode="RGBA")

    processed = load_image(path)

    assert processed.image.mode == "RGB"
    assert processed.image.getpixel((0, 0)) == (220, 30, 80)
    assert processed.metadata["color_mode"] == "RGB"


def test_rejects_images_over_pixel_budget_before_full_decode(tmp_path):
    path = save_test_image(tmp_path / "pixel-budget.png", "PNG", size=(20, 20))

    with pytest.raises(ImageTooLargeError, match="exceeding the configured limit"):
        load_image(path, max_pixels=100)


@pytest.mark.parametrize("kwargs", [{"max_dimension": 0}, {"max_pixels": True}])
def test_rejects_invalid_size_limits(tmp_path, kwargs):
    path = save_test_image(tmp_path / "image.png", "PNG")

    with pytest.raises(ValueError):
        load_image(path, **kwargs)
