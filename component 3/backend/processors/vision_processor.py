
"""Florence-2 visual descriptions, separate from OCR and explicitly unverified."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from .image_processor import ProcessedImage


VisionTask = Literal["caption", "detailed_caption"]
VisionStatus = Literal["succeeded", "empty", "failed"]


@dataclass(frozen=True, slots=True)
class VisionDescription:
    """A generated visual description, not verified factual evidence."""

    description: str
    model_name: str
    task_performed: VisionTask
    processing_device: str
    processing_status: VisionStatus
    is_ai_generated: bool = True
    is_verified: bool = False
    error: str | None = None


class VisionProcessor:
    """Lazy CUDA-first Florence-2 captioning over M6.1 ProcessedImage."""

    DEFAULT_MODEL = "florence-community/Florence-2-base"

    TASK_PROMPTS: dict[VisionTask, str] = {
        "caption": "<CAPTION>",
        "detailed_caption": "<DETAILED_CAPTION>",
    }

    def __init__(
        self,
        *,
        device: str | None = None,
        model_name: str = DEFAULT_MODEL,
        component_loader: Callable[[], tuple[Any, Any]] | None = None,
        model: Any | None = None,
        processor: Any | None = None,
    ):
        if device is not None and (
            not isinstance(device, str) or not device.strip()
        ):
            raise ValueError("device must be a non-empty string")

        self.device = (
            device.strip() if device is not None else self._default_device()
        )
        self.model_name = model_name
        self._component_loader = component_loader or self._load_components
        self._model = model
        self._processor = processor

    @staticmethod
    def _default_device() -> str:
        """Use CUDA when available; otherwise fall back to CPU."""
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except (ImportError, RuntimeError):
            return "cpu"

    def _load_components(self) -> tuple[Any, Any]:
        """Load Florence-2 lazily using the selected device."""
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=False,
        )

        model = Florence2ForConditionalGeneration.from_pretrained(
            self.model_name,
            trust_remote_code=False,
            dtype=(
                torch.float32
                if self.device == "cpu"
                else torch.float16
            ),
        )

        model.to(self.device)
        model.eval()

        return model, processor

    def _get_components(self) -> tuple[Any, Any]:
        """Initialize model and processor once, then reuse them."""
        if self._model is None or self._processor is None:
            model, processor = self._component_loader()
            self._model, self._processor = model, processor

        return self._model, self._processor

    @staticmethod
    def _description_from_output(
        parsed: Any,
        prompt: str,
    ) -> str | None:
        if isinstance(parsed, str):
            return parsed.strip()

        if isinstance(parsed, dict):
            value = parsed.get(prompt)

            if value is None:
                value = parsed.get(prompt.strip("<>"))

            if isinstance(value, str):
                return value.strip()

        return None

    def describe(
        self,
        image: ProcessedImage,
        *,
        task: VisionTask = "caption",
    ) -> VisionDescription:
        """Generate a visual description separately from OCR.

        Generated descriptions are always marked as AI-generated
        and unverified.
        """
        if not isinstance(image, ProcessedImage):
            raise TypeError(
                "image must be a ProcessedImage returned by load_image()"
            )

        if task not in self.TASK_PROMPTS:
            raise ValueError(
                "task must be 'caption' or 'detailed_caption'"
            )

        prompt = self.TASK_PROMPTS[task]

        try:
            model, processor = self._get_components()

        except Exception as exc:
            return VisionDescription(
                description="",
                model_name=self.model_name,
                task_performed=task,
                processing_device=self.device,
                processing_status="failed",
                error=(
                    f"Vision model initialization failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )

        try:
            import torch

            inputs = processor(
                text=prompt,
                images=image.image,
                return_tensors="pt",
            )

            inputs = inputs.to(self.device)

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=(
                        128 if task == "caption" else 256
                    ),
                    num_beams=3,
                    do_sample=False,
                )

            decoded = processor.batch_decode(
                generated,
                skip_special_tokens=False,
            )

            if (
                not decoded
                or not isinstance(decoded[0], str)
                or not decoded[0].strip()
            ):
                return VisionDescription(
                    description="",
                    model_name=self.model_name,
                    task_performed=task,
                    processing_device=self.device,
                    processing_status="empty",
                )

            parsed = processor.post_process_generation(
                decoded[0],
                task=prompt,
                image_size=image.image.size,
            )

            description = self._description_from_output(
                parsed,
                prompt,
            )

            if description is None:
                return VisionDescription(
                    description="",
                    model_name=self.model_name,
                    task_performed=task,
                    processing_device=self.device,
                    processing_status="failed",
                    error=(
                        "Vision model returned an empty "
                        "or invalid description."
                    ),
                )

            if not description:
                return VisionDescription(
                    description="",
                    model_name=self.model_name,
                    task_performed=task,
                    processing_device=self.device,
                    processing_status="empty",
                )

            return VisionDescription(
                description=description,
                model_name=self.model_name,
                task_performed=task,
                processing_device=self.device,
                processing_status="succeeded",
            )

        except Exception as exc:
            return VisionDescription(
                description="",
                model_name=self.model_name,
                task_performed=task,
                processing_device=self.device,
                processing_status="failed",
                error=(
                    f"Vision inference failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
