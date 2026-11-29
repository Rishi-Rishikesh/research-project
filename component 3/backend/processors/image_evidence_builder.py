"""Map image processor outputs into common content and evidence schemas.

This module only constructs in-memory records. It does not create embeddings
or persist records.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from backend.schemas import C3Input, EvidenceRecord

from .image_processor import ProcessedImage
from .ocr_processor import OCRResult
from .vision_processor import VisionDescription


InputSource = Literal["dataset", "url", "c1_c2"]


@dataclass(frozen=True, slots=True)
class ImageEvidenceBundle:
    """One shared image content record and its independently sourced evidence."""

    content_record: C3Input
    evidence_records: list[EvidenceRecord]


class ImageEvidenceBuilder:
    """Build common records from a processed image, OCR, and vision results."""

    @staticmethod
    def _content_id(image: ProcessedImage) -> str:
        """Create a repeatable ID from source identity and processed pixels."""
        path = os.path.normcase(os.path.normpath(image.original_path))
        pixels_digest = hashlib.sha256(image.image.tobytes()).hexdigest()
        identity = (
            f"truthlens:image\0{path}\0{image.image_format}\0"
            f"{image.image.size[0]}x{image.image.size[1]}\0{pixels_digest}"
        )
        return f"image_{uuid5(NAMESPACE_URL, identity).hex}"

    @staticmethod
    def _evidence_id(content_id: str, evidence_type: str) -> str:
        identity = f"truthlens:evidence\0{content_id}\0{evidence_type}"
        return f"evidence_{uuid5(NAMESPACE_URL, identity).hex}"

    @staticmethod
    def _processing_summary(result: OCRResult | VisionDescription | None) -> dict | None:
        if result is None:
            return None
        summary = {
            "model_name": result.model_name,
            "processing_status": result.processing_status,
        }
        if result.error is not None:
            summary["error"] = result.error
        if isinstance(result, VisionDescription):
            summary.update({
                "task_performed": result.task_performed,
                "is_ai_generated": result.is_ai_generated,
                "is_verified": result.is_verified,
                "processing_device": result.processing_device,
            })
        return summary

    def build(
        self,
        image: ProcessedImage,
        ocr_result: OCRResult | None,
        vision_result: VisionDescription | None,
        *,
        input_source: InputSource = "c1_c2",
        dataset_id: str | None = None,
        source_url: str | None = None,
        content_id: str | None = None,
    ) -> ImageEvidenceBundle:
        """Create a content record and zero to two distinct evidence records.

        Failed or empty processor outputs are represented in the content
        record's processing metadata and do not produce extracted evidence.
        OCR geometry is retained on OCR evidence only. Florence-2 output and
        its provenance are retained on visual-description evidence only.
        """
        if not isinstance(image, ProcessedImage):
            raise TypeError("image must be a ProcessedImage returned by load_image()")
        if ocr_result is not None and not isinstance(ocr_result, OCRResult):
            raise TypeError("ocr_result must be an OCRResult or None")
        if vision_result is not None and not isinstance(vision_result, VisionDescription):
            raise TypeError("vision_result must be a VisionDescription or None")

        resolved_content_id = self._content_id(image) if content_id is None else content_id
        processing_metadata = {
            "ocr": self._processing_summary(ocr_result),
            "vision": self._processing_summary(vision_result),
        }
        content_record = C3Input(
            content_id=resolved_content_id,
            dataset_id=dataset_id,
            input_source=input_source,
            modality="image",
            media_path=image.original_path,
            source_url=source_url,
            metadata={
                "image": dict(image.metadata),
                "processing": processing_metadata,
            },
        )

        evidence_records: list[EvidenceRecord] = []
        if (
            ocr_result is not None
            and ocr_result.processing_status == "succeeded"
            and isinstance(ocr_result.text, str)
            and ocr_result.text.strip()
        ):
            regions = [
                {
                    "text": region.text,
                    "bounding_box": region.bounding_box,
                    "confidence": region.confidence,
                }
                for region in ocr_result.regions
            ]
            evidence_records.append(EvidenceRecord(
                evidence_id=self._evidence_id(resolved_content_id, "ocr"),
                content_id=resolved_content_id,
                dataset_id=dataset_id,
                modality="image",
                evidence_type="ocr",
                extracted_content=ocr_result.text.strip(),
                source_url=source_url,
                media_path=image.original_path,
                ocr_text=ocr_result.text.strip(),
                processing_model=ocr_result.model_name,
                processing_status="succeeded",
                metadata={
                    "model_name": ocr_result.model_name,
                    "processing_status": ocr_result.processing_status,
                    "regions": regions,
                },
            ))

        if (
            vision_result is not None
            and vision_result.processing_status == "succeeded"
            and isinstance(vision_result.description, str)
            and vision_result.description.strip()
        ):
            description = vision_result.description.strip()
            evidence_records.append(EvidenceRecord(
                evidence_id=self._evidence_id(resolved_content_id, "visual_description"),
                content_id=resolved_content_id,
                dataset_id=dataset_id,
                modality="image",
                evidence_type="visual_description",
                extracted_content=description,
                source_url=source_url,
                media_path=image.original_path,
                visual_description=description,
                processing_model=vision_result.model_name,
                processing_status="succeeded",
                metadata={
                    "model_name": vision_result.model_name,
                    "task_performed": vision_result.task_performed,
                    "processing_device": vision_result.processing_device,
                    "is_ai_generated": vision_result.is_ai_generated,
                    "is_verified": vision_result.is_verified,
                },
            ))

        return ImageEvidenceBundle(content_record, evidence_records)
