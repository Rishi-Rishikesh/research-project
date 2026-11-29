
import os

import pytest
from PIL import Image, ImageDraw

from backend.processors.image_processor import ProcessedImage
from backend.processors.vision_processor import VisionProcessor


def processed_image():
    image = Image.new("RGB", (48, 32), "white")
    return ProcessedImage(
        image=image,
        original_width=48,
        original_height=32,
        processed_width=48,
        processed_height=32,
        original_path="fixture.png",
        image_format="PNG",
        metadata={},
    )


def processed_scene_image():
    image = Image.new("RGB", (512, 320), (135, 206, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 220, 512, 320), fill=(70, 150, 70))
    draw.ellipse((380, 30, 460, 110), fill=(255, 220, 0))
    draw.rectangle((120, 180, 360, 255), fill=(210, 35, 35))
    draw.rectangle((165, 140, 300, 190), fill=(210, 35, 35))
    draw.ellipse((150, 230, 205, 285), fill=(25, 25, 25))
    draw.ellipse((275, 230, 330, 285), fill=(25, 25, 25))
    return ProcessedImage(
        image=image,
        original_width=512,
        original_height=320,
        processed_width=512,
        processed_height=320,
        original_path="florence-smoke.png",
        image_format="PNG",
        metadata={"smoke_fixture": True},
    )


class Batch(dict):
    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    def __init__(self, parsed=None, decoded="generated output"):
        self.parsed = parsed
        self.decoded = decoded
        self.call = None

    def __call__(self, *, text, images, return_tensors):
        self.call = (text, images, return_tensors)
        return Batch(input_ids=[1], pixel_values=[2])

    def batch_decode(self, generated, *, skip_special_tokens):
        return [self.decoded]

    def post_process_generation(self, decoded, *, task, image_size):
        return self.parsed


class FakeModel:
    def __init__(self, generated=None, error=None):
        self.generated = generated if generated is not None else [[3, 4]]
        self.error = error
        self.generate_call = None

    def generate(self, **kwargs):
        self.generate_call = kwargs
        if self.error:
            raise self.error
        return self.generated


def processor_with(model=None, processor=None, loader=None, **kwargs):
    """Create a test processor with CPU selected by default."""
    kwargs.setdefault("device", "cpu")

    return VisionProcessor(
        model=model or FakeModel(),
        processor=processor or FakeProcessor(
            {"<CAPTION>": "A red car on a road."}
        ),
        component_loader=loader,
        **kwargs,
    )


def test_default_device_uses_cuda_when_available(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert VisionProcessor().device == "cuda"


def test_default_device_falls_back_to_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert VisionProcessor().device == "cpu"


def test_successful_caption_is_marked_ai_generated_unverified():
    model = FakeModel()
    fake_processor = FakeProcessor(
        {"<CAPTION>": "A red car on a road."}
    )

    vision = processor_with(
        model=model,
        processor=fake_processor,
    )

    result = vision.describe(processed_image())

    assert result.description == "A red car on a road."
    assert result.model_name == VisionProcessor.DEFAULT_MODEL
    assert result.task_performed == "caption"
    assert result.processing_device == "cpu"
    assert result.processing_status == "succeeded"
    assert result.is_ai_generated is True
    assert result.is_verified is False
    assert fake_processor.call[0] == "<CAPTION>"
    assert fake_processor.call[1].mode == "RGB"


def test_detailed_caption_uses_detailed_task_metadata():
    vision = processor_with(
        processor=FakeProcessor(
            {"<DETAILED_CAPTION>": "Detailed scene description."}
        )
    )

    result = vision.describe(
        processed_image(),
        task="detailed_caption",
    )

    assert result.description == "Detailed scene description."
    assert result.task_performed == "detailed_caption"
    assert result.processing_status == "succeeded"


def test_empty_output_has_empty_status():
    result = processor_with(
        processor=FakeProcessor({"<CAPTION>": "   "})
    ).describe(processed_image())

    assert result.description == ""
    assert result.processing_status == "empty"
    assert result.error is None


def test_empty_decoded_output_has_empty_status():
    result = processor_with(
        processor=FakeProcessor(decoded="")
    ).describe(processed_image())

    assert result.processing_status == "empty"


def test_invalid_output_is_reported():
    result = processor_with(
        processor=FakeProcessor(
            parsed={"unexpected": ["not text"]}
        )
    ).describe(processed_image())

    assert result.processing_status == "failed"
    assert result.description == ""
    assert "invalid description" in result.error


def test_model_initialization_failure_is_reported():
    def loader():
        raise RuntimeError("checkpoint unavailable")

    result = VisionProcessor(
        device="cpu",
        component_loader=loader,
    ).describe(processed_image())

    assert result.processing_status == "failed"
    assert result.processing_device == "cpu"
    assert "initialization failed" in result.error
    assert "checkpoint unavailable" in result.error


def test_inference_failure_is_reported():
    model = FakeModel(
        error=RuntimeError("generation failed")
    )

    result = processor_with(model=model).describe(
        processed_image()
    )

    assert result.processing_status == "failed"
    assert "inference failed" in result.error
    assert "generation failed" in result.error


def test_components_initialize_lazily_once_and_are_reused():
    calls = []
    model = FakeModel()
    fake_processor = FakeProcessor(
        {"<CAPTION>": "A scene."}
    )

    def loader():
        calls.append("load")
        return model, fake_processor

    vision = VisionProcessor(
        device="cpu",
        component_loader=loader,
    )

    assert calls == []

    first = vision.describe(processed_image())
    second = vision.describe(processed_image())

    assert calls == ["load"]
    assert first.description == second.description == "A scene."


@pytest.mark.skipif(
    os.getenv("RUN_FLORENCE_SMOKE") != "1",
    reason="opt-in real Florence-2 model smoke test",
)
def test_real_florence_model_smoke():
    # Uses the cached Florence-2 model and a simple, recognizable scene.
    result = VisionProcessor(device="cpu").describe(processed_scene_image())

    assert result.processing_status == "succeeded", result.error
    assert result.description.strip()
    assert result.processing_device == "cpu"
