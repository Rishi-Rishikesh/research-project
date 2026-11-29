# backend/inputs/c2_input.py

from backend.schemas import C3Input


def convert_c2_result(data):

    prediction = data.get("prediction")

    if prediction not in ("Fake", "Real"):
        raise ValueError("Invalid or missing C2 prediction.")

    score = data.get("credibility_score")

    if score is not None and not 0 <= score <= 1:
        raise ValueError("Credibility score must be between 0 and 1.")

    return C3Input(
        content_id=data["content_id"],
        dataset_id=data.get("dataset_id"),
        input_source="c1_c2",
        content=data["content"],
        prediction=prediction,
        credibility_score=score,
        xai_outputs=data.get("xai_outputs"),
        metadata=data.get("metadata", {})
    )
