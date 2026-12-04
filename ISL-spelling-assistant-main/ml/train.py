
import os
import json
import hashlib
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf
from pymongo import MongoClient
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sequences.jsonl"
SAMPLES_DATA = ROOT / "data" / "samples.jsonl"
MODELS = ROOT / "ml" / "models"


def _load_env():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_env()

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 128

STORAGE = os.getenv("STORAGE", "json").lower()
MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://127.0.0.1:27017"
)
MONGO_DB = os.getenv("MONGO_DB", "isl_spelling")

mongo_client = None
mongo_db = None
mongo_collection = None
mongo_samples_collection = None


def compute_hash(payload):
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_db():
    global mongo_client, mongo_db

    if STORAGE != "mongo":
        return None

    if mongo_db is None:
        try:
            mongo_client = MongoClient(
                MONGO_URI,
                serverSelectionTimeoutMS=5000
            )

            mongo_client.admin.command("ping")

            mongo_db = mongo_client[MONGO_DB]

        except Exception as e:
            raise RuntimeError(
                "Cannot connect to MongoDB: " + str(e)
            )

    return mongo_db


def get_collection():
    global mongo_collection

    if STORAGE != "mongo":
        return None

    if mongo_collection is None:
        db = get_db()
        mongo_collection = db["gesture_sequences"]

        mongo_collection.create_index(
            [("label", 1), ("session", 1)]
        )
        mongo_collection.create_index("createdAt")
        mongo_collection.create_index(
            "sampleHash",
            unique=True,
            sparse=True
        )

    return mongo_collection


def get_samples_collection():
    global mongo_samples_collection

    if STORAGE != "mongo":
        return None

    if mongo_samples_collection is None:
        db = get_db()
        mongo_samples_collection = db["gesture_samples"]

        mongo_samples_collection.create_index(
            [("label", 1), ("session", 1)]
        )
        mongo_samples_collection.create_index("createdAt")
        mongo_samples_collection.create_index(
            "sampleHash",
            unique=True,
            sparse=True
        )

    return mongo_samples_collection


def save_sequence(record):
    doc = dict(record)
    doc.setdefault(
        "createdAt",
        datetime.now(timezone.utc).isoformat()
    )

    if STORAGE == "mongo":
        doc.setdefault(
            "sampleHash",
            compute_hash({
                "label": doc["label"],
                "session": doc["session"],
                "sequence": doc["sequence"]
            })
        )
        collection = get_collection()
        collection.update_one(
            {"sampleHash": doc["sampleHash"]},
            {"$setOnInsert": doc},
            upsert=True
        )
    else:
        DATA.parent.mkdir(parents=True, exist_ok=True)

        with DATA.open("a", encoding="utf-8") as f:
            f.write(json.dumps(doc) + "\n")


def get_dataset_stats():
    if STORAGE == "mongo":
        seq_rows = list(
            get_collection().find(
                {},
                {"_id": 0, "label": 1, "session": 1}
            )
        )
        sample_rows = list(
            get_samples_collection().find(
                {},
                {"_id": 0, "label": 1, "session": 1}
            )
        )
    else:
        seq_rows = [
            json.loads(line)
            for line in DATA.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if DATA.exists() else []
        sample_rows = [
            json.loads(line)
            for line in SAMPLES_DATA.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if SAMPLES_DATA.exists() else []

    return {
        "storage": STORAGE,
        "database": MONGO_DB if STORAGE == "mongo" else None,
        "sequences": {
            "count": len(seq_rows),
            "labels": dict(sorted(Counter(r["label"] for r in seq_rows).items())),
            "sessions": dict(sorted(Counter(r["session"] for r in seq_rows).items()))
        },
        "gestures": {
            "count": len(sample_rows),
            "labels": dict(sorted(Counter(r["label"] for r in sample_rows).items())),
            "sessions": dict(sorted(Counter(r["session"] for r in sample_rows).items()))
        }
    }


def load_dataset():
    if STORAGE == "mongo":
        collection = get_collection()

        rows = list(
            collection.find({}, {"_id": 0}).sort("createdAt", 1)
        )
    else:
        if not DATA.exists():
            raise ValueError(
                "No LSTM sequences found. Collect new gestures first."
            )

        rows = [
            json.loads(line)
            for line in DATA.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if not rows:
        raise ValueError(
            "No gesture sequences found. Collect training data first."
        )

    return rows


def split_sessions(y, groups, labels=None):
    """Split indices into session-disjoint (train, val, test) sets covering all labels.

    Supports multiple signers recording different subsets of labels in independent
    sessions while guaranteeing zero session overlap across splits.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    if labels is None:
        labels = sorted(set(y))
    label_set = set(labels)

    sessions_by_label = {
        label: sorted(set(groups[y == label]))
        for label in labels
    }
    session_counts = {}
    for session in groups:
        session_counts[session] = session_counts.get(session, 0) + 1

    all_sessions = sorted(session_counts)
    total = len(y)
    targets = (0.6, 0.2, 0.2)

    best_split = None
    best_score = float("inf")

    for seed in range(100):
        trv, te = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=seed
            ).split(y, y, groups)
        )

        tr0, va0 = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.25,
                random_state=seed
            ).split(y[trv], y[trv], groups[trv])
        )

        tr, va = trv[tr0], trv[va0]

        if all(
            set(y[idx]) == label_set
            for idx in (tr, va, te)
        ):
            score = (
                abs(len(tr) / total - targets[0])
                + abs(len(va) / total - targets[1])
                + abs(len(te) / total - targets[2])
            )
            if score < best_score:
                best_score = score
                best_split = (tr, va, te)

    if best_split is not None:
        return best_split

    for seed in range(200):
        rng = np.random.default_rng(seed)
        assigned = {}
        split_totals = [0, 0, 0]

        ordered_labels = list(labels)
        rng.shuffle(ordered_labels)
        ordered_labels.sort(key=lambda lbl: len(sessions_by_label[lbl]))

        failed = False
        for label in ordered_labels:
            sess_list = sessions_by_label[label]
            covered = {
                assigned[s]
                for s in sess_list
                if s in assigned
            }
            missing = [k for k in (2, 1, 0) if k not in covered]
            if not missing:
                continue

            free = [s for s in sess_list if s not in assigned]
            if len(free) < len(missing):
                failed = True
                break

            rng.shuffle(free)
            for k, session in zip(missing, free):
                assigned[session] = k
                split_totals[k] += session_counts[session]

        if failed:
            continue

        remaining = [s for s in all_sessions if s not in assigned]
        rng.shuffle(remaining)
        for session in remaining:
            deficit_split = max(
                range(3),
                key=lambda k: targets[k] * total - split_totals[k]
            )
            assigned[session] = deficit_split
            split_totals[deficit_split] += session_counts[session]

        tr = np.where([assigned[g] == 0 for g in groups])[0]
        va = np.where([assigned[g] == 1 for g in groups])[0]
        te = np.where([assigned[g] == 2 for g in groups])[0]

        if all(
            set(y[idx]) == label_set
            for idx in (tr, va, te)
        ):
            score = (
                abs(len(tr) / total - targets[0])
                + abs(len(va) / total - targets[1])
                + abs(len(te) / total - targets[2])
            )
            if score < best_score:
                best_score = score
                best_split = (tr, va, te)

    return best_split


def train():
    rows = load_dataset()

    x = np.asarray(
        [r["sequence"] for r in rows],
        dtype=np.float32
    )

    y = np.asarray([r["label"] for r in rows])
    groups = np.asarray([r["session"] for r in rows])

    if x.shape[1:] != (SEQUENCE_LENGTH, FEATURE_COUNT):
        raise ValueError(
            f"Expected sequences shaped ({SEQUENCE_LENGTH}, "
            f"{FEATURE_COUNT}), received {x.shape[1:]}."
        )

    if not np.isfinite(x).all():
        raise ValueError("Dataset contains invalid numerical values.")

    labels = sorted(set(y))

    if len(labels) < 2:
        raise ValueError("Collect at least two different gesture labels.")

    for label in labels:
        indices = y == label

        if (
            indices.sum() < 30
            or len(set(groups[indices])) < 3
        ):
            raise ValueError(
                f"{label}: need 30+ sequences across at least "
                "3 independent sessions."
            )

    split = split_sessions(y, groups, labels)

    if split is None:
        raise ValueError(
            "Cannot create session-independent train, validation "
            "and test sets. Record more complete sessions for every label."
        )

    tr, va, te = split

    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    encoded_y = np.asarray(
        [label_to_id[label] for label in y],
        dtype=np.int32
    )

    tf.keras.utils.set_random_seed(42)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(SEQUENCE_LENGTH, FEATURE_COUNT)
        ),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(
            len(labels),
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    )

    model.fit(
        x[tr],
        encoded_y[tr],
        validation_data=(x[va], encoded_y[va]),
        epochs=40,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1
    )

    probabilities = model.predict(x[te], verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    test_accuracy = accuracy_score(
        encoded_y[te],
        predictions
    )

    matrix = confusion_matrix(
        encoded_y[te],
        predictions,
        labels=list(range(len(labels)))
    )

    report = {
        "model": "LSTM",
        "dataset_storage": STORAGE,
        "sequence_length": SEQUENCE_LENGTH,
        "features_per_frame": FEATURE_COUNT,
        "samples": len(rows),
        "labels": labels,
        "missing_alphabet": sorted(
            set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - set(labels)
        ),
        "test_accuracy": test_accuracy,
        "classification_report": classification_report(
            encoded_y[te],
            predictions,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": matrix.tolist(),
        "split_counts": {
            "train": len(tr),
            "validation": len(va),
            "test": len(te)
        },
        "sessions": {
            name: sorted(set(groups[idx]))
            for name, idx in [
                ("train", tr),
                ("validation", va),
                ("test", te)
            ]
        }
    }

    MODELS.mkdir(parents=True, exist_ok=True)

    model.save(MODELS / "alphabet.keras")

    (MODELS / "labels.json").write_text(
        json.dumps(labels, indent=2),
        encoding="utf-8"
    )

    (MODELS / "evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    return report


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
