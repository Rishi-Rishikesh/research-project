import pytest
from pydantic import ValidationError

from backend.schemas import C3Input, EvidenceRecord


def test_c3_input_keeps_ground_truth_separate_from_prediction():
    item = C3Input(
        content_id="C1", dataset_id="D1", input_source="dataset",
        content="A claim", ground_truth="false", prediction="Real"
    )
    assert item.ground_truth == "false"
    assert item.prediction == "Real"
    assert item.dataset_id == "D1"


def test_c3_input_rejects_missing_content_and_media():
    with pytest.raises(ValidationError):
        C3Input(content_id="C1", input_source="url")


def test_c3_input_rejects_invalid_score_and_modality():
    with pytest.raises(ValidationError):
        C3Input(content_id="C1", input_source="dataset", content="x", credibility_score=1.2)
    with pytest.raises(ValidationError):
        C3Input(content_id="C1", input_source="dataset", content="x", modality="document")


def test_text_evidence():
    record = EvidenceRecord(
        evidence_id="E1", content_id="C1", dataset_id="D1", modality="text",
        evidence_type="text", extracted_content="Article passage"
    )
    assert record.evidence_id == "E1"
    assert record.timestamp is None


def test_image_evidence_with_ocr_and_description():
    record = EvidenceRecord(
        evidence_id="E2", content_id="C2", modality="image",
        evidence_type="ocr", extracted_content="Sale today", media_path="image.png",
        ocr_text="Sale today", visual_description="A red sign"
    )
    assert record.ocr_text == "Sale today"
    assert record.visual_description == "A red sign"


def test_video_evidence_has_frame_and_timestamp():
    record = EvidenceRecord(
        evidence_id="E3", content_id="C3", modality="video",
        evidence_type="visual_description", extracted_content="A person enters",
        media_id="V1", frame_id="F4", timestamp=12.5,
        visual_description="A person enters"
    )
    assert record.frame_id == "F4"
    assert record.timestamp == 12.5


def test_video_evidence_requires_frame_and_timestamp():
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="E4", content_id="C3", modality="video",
            evidence_type="transcript", extracted_content="Hello"
        )