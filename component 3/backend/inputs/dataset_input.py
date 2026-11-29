# backend/inputs/dataset_input.py

import pandas as pd
from backend.schemas import C3Input


def load_dataset(path):
    return pd.read_csv(path)


def convert_dataset_record(row, index):
    return C3Input(
        content_id=f"DATASET_{index}",
        input_source="dataset",
        content=str(row["statement"]),
        ground_truth=str(row["label"]),
        metadata={
            "dataset": "LIAR",
            "speaker": row.get("speaker", None)
        }
    )