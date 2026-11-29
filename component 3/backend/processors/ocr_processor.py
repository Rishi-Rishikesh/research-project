"""OCR extraction from preprocessed images using lazy RapidOCR initialization."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Literal

import numpy as np

from .image_processor import ProcessedImage


OCRStatus = Literal["succeeded", "no_text", "failed"]


@dataclass(frozen=True, slots=True)
class OCRTextRegion:
    """One recognized text line and its polygon in processed-image pixels."""

    text: str
    bounding_box: list[list[float]]
    confidence: float


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Raw text recognition output; it is not factual verification or a caption."""

    text: str
    regions: list[OCRTextRegion]
    model_name: str
    processing_status: OCRStatus
    error: str | None = None


class OCRProcessor:
    """Run RapidOCR over a ``ProcessedImage`` without copying its pixels.

    The RapidOCR package and its model are loaded only on the first call.
    Engine initialization and inference failures are returned as ``failed``
    results so callers can report processing status without losing provenance.
    """

    MODEL_NAME = "RapidOCR (PP-OCRv6 small, ONNX Runtime)"

    def __init__(
        self,
        *,
        engine: Any | None = None,
        engine_factory: Callable[[], Any] | None = None,
        model_name: str = MODEL_NAME,
    ):
        self.model_name = model_name
        self._engine = engine
        self._engine_factory = engine_factory or self._create_engine

    @staticmethod
    def _create_engine():
        from rapidocr import RapidOCR

        # RapidOCR 3.x defaults each pipeline stage to ONNX Runtime.
        return RapidOCR()

    def _get_engine(self):
        if self._engine is None:
            self._engine = self._engine_factory()
        return self._engine

    def extract(self, image: ProcessedImage) -> OCRResult:
        """Extract text, regions, polygons, and confidence scores from image."""
        if not isinstance(image, ProcessedImage):
            raise TypeError("image must be a ProcessedImage returned by load_image()")

        try:
            engine = self._get_engine()
        except Exception as exc:
            return OCRResult(
                text="", regions=[], model_name=self.model_name,
                processing_status="failed",
                error=f"OCR engine initialization failed: {type(exc).__name__}: {exc}",
            )

        try:
            # RapidOCR accepts PIL images directly, avoiding an RGB/BGR array copy.
            raw = engine(image.image)
            texts = getattr(raw, "txts", None) or ()
            boxes = getattr(raw, "boxes", None)
            scores = getattr(raw, "scores", None) or ()
            if not texts:
                return OCRResult("", [], self.model_name, "no_text")
            if boxes is None or len(boxes) != len(texts) or len(scores) != len(texts):
                raise ValueError("OCR engine returned mismatched text, box, and confidence counts")

            regions: list[OCRTextRegion] = []
            for text, box, score in zip(texts, boxes, scores):
                recognized = str(text).strip()
                if not recognized:
                    continue
                coordinates = np.asarray(box, dtype=np.float64)
                confidence = float(score)
                if coordinates.ndim != 2 or coordinates.shape[1] != 2 or coordinates.shape[0] < 4:
                    raise ValueError("OCR engine returned an invalid polygon")
                if not np.isfinite(coordinates).all():
                    raise ValueError("OCR engine returned non-finite box coordinates")
                if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError("OCR engine returned an invalid confidence score")
                regions.append(OCRTextRegion(
                    text=recognized,
                    bounding_box=coordinates.tolist(),
                    confidence=confidence,
                ))

            if not regions:
                return OCRResult("", [], self.model_name, "no_text")
            return OCRResult(
                text="\n".join(region.text for region in regions),
                regions=regions,
                model_name=self.model_name,
                processing_status="succeeded",
            )
        except Exception as exc:
            return OCRResult(
                text="", regions=[], model_name=self.model_name,
                processing_status="failed",
                error=f"OCR execution failed: {type(exc).__name__}: {exc}",
            )
