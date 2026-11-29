from PIL import Image

from backend.processors.image_evidence_builder import ImageEvidenceBuilder
from backend.processors.image_processor import ProcessedImage
from backend.processors.ocr_processor import OCRResult, OCRTextRegion
from backend.processors.vision_processor import VisionDescription
from backend.schemas import C3Input, EvidenceRecord


def processed_image(color="white", path="fixture.png"):
    image = Image.new("RGB", (48, 32), color)
    return ProcessedImage(
        image=image,
        original_width=48,
        original_height=32,
        processed_width=48,
        processed_height=32,
        original_path=path,
        image_format="PNG",
        metadata={"color_mode": "RGB", "processed_dimensions": {"width": 48, "height": 32}},
    )


def ocr_result(text="A sign", *, status="succeeded"):
    regions = [OCRTextRegion(
        text="A sign",
        bounding_box=[[1.0, 2.0], [20.0, 2.0], [20.0, 12.0], [1.0, 12.0]],
        confidence=0.93,
    )] if text else []
    return OCRResult(
        text=text,
        regions=regions,
        model_name="RapidOCR test model",
        processing_status=status,
        error="OCR unavailable" if status == "failed" else None,
    )


def vision_result(description="A street sign", *, status="succeeded"):
    return VisionDescription(
        description=description,
        model_name="florence-community/Florence-2-base",
        task_performed="caption",
        processing_device="cpu",
        processing_status=status,
        is_ai_generated=True,
        is_verified=False,
        error="caption failed" if status == "failed" else None,
    )


def test_successful_outputs_create_separate_common_evidence_records_with_provenance():
    bundle = ImageEvidenceBuilder().build(
        processed_image(), ocr_result(), vision_result(),
        dataset_id="dataset-1", source_url="https://example.test/image.png",
    )

    assert isinstance(bundle.content_record, C3Input)
    assert bundle.content_record.modality == "image"
    assert bundle.content_record.input_source == "c1_c2"
    assert bundle.content_record.dataset_id == "dataset-1"
    assert bundle.content_record.source_url == "https://example.test/image.png"
    assert bundle.content_record.media_path == "fixture.png"
    assert len(bundle.evidence_records) == 2
    ocr, visual = bundle.evidence_records
    assert all(isinstance(record, EvidenceRecord) for record in bundle.evidence_records)

    assert ocr.evidence_type == "ocr"
    assert ocr.extracted_content == ocr.ocr_text == "A sign"
    assert ocr.visual_description is None
    assert ocr.processing_model == "RapidOCR test model"
    assert ocr.metadata["model_name"] == "RapidOCR test model"
    assert ocr.metadata["processing_status"] == "succeeded"
    assert ocr.metadata["regions"] == [{
        "text": "A sign",
        "bounding_box": [[1.0, 2.0], [20.0, 2.0], [20.0, 12.0], [1.0, 12.0]],
        "confidence": 0.93,
    }]

    assert visual.evidence_type == "visual_description"
    assert visual.extracted_content == visual.visual_description == "A street sign"
    assert visual.ocr_text is None
    assert visual.processing_model == "florence-community/Florence-2-base"
    assert visual.metadata == {
        "model_name": "florence-community/Florence-2-base",
        "task_performed": "caption",
        "processing_device": "cpu",
        "is_ai_generated": True,
        "is_verified": False,
    }


def test_ocr_only_output_creates_only_ocr_evidence():
    bundle = ImageEvidenceBuilder().build(processed_image(), ocr_result(), None)

    assert [record.evidence_type for record in bundle.evidence_records] == ["ocr"]
    assert bundle.content_record.metadata["processing"]["vision"] is None


def test_vision_only_output_creates_only_visual_evidence():
    bundle = ImageEvidenceBuilder().build(processed_image(), None, vision_result())

    assert [record.evidence_type for record in bundle.evidence_records] == ["visual_description"]
    assert bundle.content_record.metadata["processing"]["ocr"] is None


def test_both_empty_outputs_create_no_evidence():
    bundle = ImageEvidenceBuilder().build(
        processed_image(), ocr_result("", status="no_text"), vision_result("", status="empty")
    )

    assert bundle.content_record.modality == "image"
    assert bundle.evidence_records == []


def test_failed_processor_outputs_are_reported_without_evidence():
    bundle = ImageEvidenceBuilder().build(
        processed_image(), ocr_result("partial", status="failed"),
        vision_result("partial caption", status="failed"),
    )

    assert bundle.evidence_records == []
    assert bundle.content_record.metadata["processing"]["ocr"]["error"] == "OCR unavailable"
    assert bundle.content_record.metadata["processing"]["vision"]["error"] == "caption failed"


def test_missing_vision_description_is_skipped_even_if_status_says_succeeded():
    bundle = ImageEvidenceBuilder().build(processed_image(), None, vision_result("   "))

    assert bundle.evidence_records == []


def test_ids_are_stable_and_evidence_ids_are_distinct_and_link_to_content():
    builder = ImageEvidenceBuilder()
    image = processed_image()
    first = builder.build(image, ocr_result(), vision_result())
    second = builder.build(image, ocr_result(), vision_result())

    assert first.content_record.content_id == second.content_record.content_id
    assert [item.evidence_id for item in first.evidence_records] == [
        item.evidence_id for item in second.evidence_records
    ]
    assert len({item.evidence_id for item in first.evidence_records}) == 2
    assert all(item.content_id == first.content_record.content_id for item in first.evidence_records)


def test_pixel_content_and_explicit_content_id_produce_expected_identity():
    builder = ImageEvidenceBuilder()
    white = builder.build(processed_image("white"), None, None)
    red = builder.build(processed_image("red"), None, None)
    supplied = builder.build(processed_image(), None, None, content_id="caller-content-7")

    assert white.content_record.content_id != red.content_record.content_id
    assert supplied.content_record.content_id == "caller-content-7"
