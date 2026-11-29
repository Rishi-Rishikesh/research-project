import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.processors.image_processor import ProcessedImage
from backend.processors.ocr_processor import OCRProcessor


def processed_image():
    image = Image.new("RGB", (80, 60), "white")
    return ProcessedImage(
        image=image, original_width=80, original_height=60,
        processed_width=80, processed_height=60, original_path="fixture.png",
        image_format="PNG", metadata={},
    )


def processed_text_image():
    image = Image.new("RGB", (900, 180), "white")
    ImageDraw.Draw(image).text(
        (24, 35), "BREAKING NEWS", font=ImageFont.load_default(size=72), fill="black"
    )
    return ProcessedImage(
        image=image, original_width=900, original_height=180,
        processed_width=900, processed_height=180,
        original_path="rapidocr-smoke.png", image_format="PNG",
        metadata={"smoke_fixture": True},
    )


def output(texts, scores=None, boxes=None):
    return SimpleNamespace(
        txts=texts,
        scores=scores if scores is not None else [0.9] * len(texts),
        boxes=boxes if boxes is not None else [
            [[1, 2], [30, 2], [30, 12], [1, 12]] for _ in texts
        ],
    )


def test_extracts_text_and_structured_region():
    # A callable object is used because Python special methods are resolved on its class.
    class Engine:
        def __call__(self, image):
            assert image is processed.image
            return output(["Claim text"])

    processed = processed_image()
    result = OCRProcessor(engine=Engine()).extract(processed)

    assert result.text == "Claim text"
    assert result.processing_status == "succeeded"
    assert result.model_name
    assert result.regions[0].text == "Claim text"
    assert result.regions[0].bounding_box == [[1, 2], [30, 2], [30, 12], [1, 12]]
    assert result.regions[0].confidence == pytest.approx(0.9)


def test_combines_multiple_regions_in_engine_order():
    class Engine:
        def __call__(self, image):
            return output(
                ["First line", "Second line"], [0.98, 0.72],
                [
                    [[1, 2], [20, 2], [20, 10], [1, 10]],
                    [[1, 15], [30, 15], [30, 24], [1, 24]],
                ],
            )

    result = OCRProcessor(engine=Engine()).extract(processed_image())

    assert result.text == "First line\nSecond line"
    assert len(result.regions) == 2
    assert [region.confidence for region in result.regions] == [0.98, 0.72]


def test_no_detected_text_has_no_text_status():
    class Engine:
        def __call__(self, image):
            return output([])

    result = OCRProcessor(engine=Engine()).extract(processed_image())
    assert result.text == ""
    assert result.regions == []
    assert result.processing_status == "no_text"
    assert result.error is None


def test_initialization_is_lazy_and_failure_is_reported():
    calls = []

    def factory():
        calls.append("init")
        raise RuntimeError("model files unavailable")

    processor = OCRProcessor(engine_factory=factory)
    assert calls == []
    result = processor.extract(processed_image())

    assert calls == ["init"]
    assert result.processing_status == "failed"
    assert "initialization failed" in result.error
    assert "model files unavailable" in result.error


def test_execution_error_is_reported():
    class Engine:
        def __call__(self, image):
            raise RuntimeError("inference failed")

    result = OCRProcessor(engine=Engine()).extract(processed_image())
    assert result.processing_status == "failed"
    assert "execution failed" in result.error
    assert "inference failed" in result.error


def test_reuses_same_initialized_engine_for_repeated_calls():
    creations = []

    class Engine:
        def __call__(self, image):
            return output(["Reusable"])

    def factory():
        creations.append(1)
        return Engine()

    processor = OCRProcessor(engine_factory=factory)
    first = processor.extract(processed_image())
    second = processor.extract(processed_image())

    assert creations == [1]
    assert first.text == second.text == "Reusable"


def test_invalid_engine_box_and_confidence_are_reported():
    class Engine:
        def __call__(self, image):
            return output(["bad"], [1.5])

    result = OCRProcessor(engine=Engine()).extract(processed_image())
    assert result.processing_status == "failed"
    assert "invalid confidence" in result.error


@pytest.mark.skipif(os.getenv("RUN_RAPIDOCR_SMOKE") != "1", reason="opt-in real RapidOCR model smoke test")
def test_real_rapidocr_model_smoke():
    # Uses a high-contrast generated text image and the installed RapidOCR model.
    processor = OCRProcessor()
    result = processor.extract(processed_text_image())
    assert result.processing_status == "succeeded", result.error
    assert "BREAKING" in result.text.upper()
    assert "NEWS" in result.text.upper()
