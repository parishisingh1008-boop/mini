
import os
import json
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
MODELS = ROOT / "ml" / "models"

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 128

STORAGE = os.getenv("STORAGE", "json").lower()
MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://127.0.0.1:27017"
)

mongo_client = None
mongo_collection = None


def get_collection():
    global mongo_client, mongo_collection

    if STORAGE != "mongo":
        return None

    if mongo_collection is None:
        try:
            mongo_client = MongoClient(
                MONGO_URI,
                serverSelectionTimeoutMS=5000
            )

            mongo_client.admin.command("ping")

            db = mongo_client["isl_spelling"]
            mongo_collection = db["gesture_sequences"]

            mongo_collection.create_index(
                [("label", 1), ("session", 1)]
            )

            mongo_collection.create_index("createdAt")

        except Exception as e:
            raise RuntimeError(
                "Cannot connect to MongoDB: " + str(e)
            )

    return mongo_collection


def save_sequence(record):
    if STORAGE == "mongo":
        collection = get_collection()
        collection.insert_one(record)
    else:
        DATA.parent.mkdir(parents=True, exist_ok=True)

        with DATA.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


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

    split = None

    for seed in range(100):
        trv, te = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=seed
            ).split(x, y, groups)
        )

        tr0, va0 = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.25,
                random_state=seed
            ).split(x[trv], y[trv], groups[trv])
        )

        tr = trv[tr0]
        va = trv[va0]

        if all(
            set(y[idx]) == set(labels)
            for idx in (tr, va, te)
        ):
            split = tr, va, te
            break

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
