"""Generate a BGE query vector and search PostgreSQL evidence.

Run from the repository root with DATABASE_URL configured:
    python -m scripts.semantic_search "claim or question to investigate"
"""

from __future__ import annotations

import argparse

from backend.database.connection import database_url, make_engine, make_session_factory
from backend.database.repository import TruthLensRepository
from backend.embeddings.embedder import BGEEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Text to search for")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset-id")
    parser.add_argument("--modality", help="Optional evidence modality filter")
    args = parser.parse_args()

    query_embedding = BGEEmbedder().encode_one(args.query)
    engine = make_engine(database_url())
    factory = make_session_factory(engine)
    try:
        with factory() as session:
            results = TruthLensRepository(session).semantic_search(
                query_embedding,
                top_k=args.top_k,
                dataset_id=args.dataset_id,
                modality=args.modality,
            )
        if not results:
            print("No matching evidence found.")
            return
        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. evidence_id={result['evidence_id']} "
                f"similarity={result['similarity']:.4f} "
                f"distance={result['cosine_distance']:.4f} "
                f"modality={result['modality']} dataset_id={result['dataset_id']}"
            )
            print(f"   {result['extracted_content']}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
