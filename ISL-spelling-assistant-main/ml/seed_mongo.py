"""Seed the shared MongoDB database with existing sequence and gesture datasets.

Imports:
- data/sequences.jsonl -> isl_spelling.gesture_sequences
- data/samples.jsonl   -> isl_spelling.gesture_samples

Uses deterministic SHA-256 sampleHash upserts so repeated runs or multiple
contributors seeding the same base dataset never create duplicate records.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient, UpdateOne

from train import (
    ROOT,
    DATA as SEQUENCES_PATH,
    SAMPLES_DATA as SAMPLES_PATH,
    MONGO_URI,
    MONGO_DB,
    compute_hash,
)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _upsert_dataset(collection, rows: list[dict], kind: str, source_name: str) -> dict:
    if not rows:
        return {"total_in_file": 0, "inserted": 0, "existing": 0}

    collection.create_index([("label", 1), ("session", 1)])
    collection.create_index("createdAt")
    collection.create_index("sampleHash", unique=True, sparse=True)

    now = datetime.now(timezone.utc).isoformat()
    ops = []

    for row in rows:
        if kind == "sequence":
            hash_payload = {
                "label": row["label"],
                "session": row["session"],
                "sequence": row["sequence"],
            }
        else:
            hash_payload = {
                "label": row["label"],
                "session": row["session"],
                "features": row["features"],
            }

        sample_hash = row.get("sampleHash") or compute_hash(hash_payload)
        doc = {
            **row,
            "sampleHash": sample_hash,
            "source": row.get("source", source_name),
            "createdAt": row.get("createdAt", now),
        }
        ops.append(
            UpdateOne(
                {"sampleHash": sample_hash},
                {"$setOnInsert": doc},
                upsert=True,
            )
        )

    result = collection.bulk_write(ops, ordered=False)
    inserted = result.upserted_count
    return {
        "total_in_file": len(rows),
        "inserted": inserted,
        "existing": len(rows) - inserted,
    }


def seed_all(
    mongo_uri: str = MONGO_URI,
    db_name: str = MONGO_DB,
    sequences_path: Path = SEQUENCES_PATH,
    samples_path: Path = SAMPLES_PATH,
) -> dict:
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    db = client[db_name]

    seq_rows = _read_jsonl(sequences_path)
    sample_rows = _read_jsonl(samples_path)

    seq_result = _upsert_dataset(
        db["gesture_sequences"],
        seq_rows,
        kind="sequence",
        source_name=f"seed:{sequences_path.name}",
    )
    sample_result = _upsert_dataset(
        db["gesture_samples"],
        sample_rows,
        kind="gesture",
        source_name=f"seed:{samples_path.name}",
    )

    return {
        "database": db_name,
        "gesture_sequences": {
            **seq_result,
            "collection_total": db["gesture_sequences"].count_documents({}),
        },
        "gesture_samples": {
            **sample_result,
            "collection_total": db["gesture_samples"].count_documents({}),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Seed shared MongoDB with existing sequences and gesture datasets."
    )
    parser.add_argument(
        "--uri",
        default=os.getenv("MONGO_URI", MONGO_URI),
        help="MongoDB connection URI",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("MONGO_DB", MONGO_DB),
        help="MongoDB database name",
    )
    parser.add_argument(
        "--sequences",
        type=Path,
        default=SEQUENCES_PATH,
        help="Path to sequences JSONL file",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=SAMPLES_PATH,
        help="Path to static gesture samples JSONL file",
    )
    args = parser.parse_args()

    summary = seed_all(
        mongo_uri=args.uri,
        db_name=args.db,
        sequences_path=args.sequences,
        samples_path=args.samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
