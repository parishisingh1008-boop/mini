
import base64
import sys
import threading
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from features import normalize
from train import (
    train,
    MODELS,
    SEQUENCE_LENGTH,
    FEATURE_COUNT,
    STORAGE,
    save_sequence,
    get_dataset_stats
)


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="ISL LSTM Recognition",
    version="2.2.0"
)

lock = threading.Lock()

detector = None
model = None
labels = []

asset = Path(__file__).parent / "models" / "hand_landmarker.task"


# --------------------------------------------------
# MEDIAPIPE HAND DETECTOR
# --------------------------------------------------

if not asset.exists():

    print("ERROR: Hand landmarker model not found:", asset)

else:

    try:

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(asset)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3
        )

        detector = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )

        print("MediaPipe hand detector loaded successfully.")

    except Exception as e:

        print("MediaPipe initialization failed:", str(e))
        detector = None


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

def reload():

    global model, labels

    model_path = MODELS / "alphabet.keras"
    labels_path = MODELS / "labels.json"

    if model_path.exists() and labels_path.exists():

        model = tf.keras.models.load_model(model_path)

        labels = json.loads(
            labels_path.read_text(encoding="utf-8")
        )

        print("LSTM model loaded successfully.")
        print("Labels:", labels)

    else:

        model = None
        labels = []

        print("No trained LSTM model found yet.")


reload()


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class Frame(BaseModel):

    image: str | None = Field(default=None, max_length=1800000)

    sequence: list[list[float]] | None = None


class SequencePredict(BaseModel):

    sequence: list[list[float]] = Field(
        min_length=SEQUENCE_LENGTH,
        max_length=SEQUENCE_LENGTH
    )


class Sample(BaseModel):

    sequence: list[list[float]] = Field(
        min_length=SEQUENCE_LENGTH,
        max_length=SEQUENCE_LENGTH
    )

    label: str = Field(
        pattern=r"^[A-Z][A-Z ]{0,63}$"
    )

    session: str = Field(
        min_length=1,
        max_length=100
    )

    variant: str = Field(
        default="ordinary",
        pattern=r"^(ordinary|reversed)$"
    )

    palmDirection: str = Field(
        default="",
        max_length=120
    )

    fingerPosition: str = Field(
        default="",
        max_length=120
    )

    twoHandContact: str = Field(
        default="",
        max_length=120
    )


class MaskFrame(BaseModel):

    image: str = Field(max_length=1800000)


# --------------------------------------------------
# SEQUENCE VALIDATION
# --------------------------------------------------

def validate_sequence(sequence):

    array = np.asarray(
        sequence,
        dtype=np.float32
    )

    if array.shape != (
        SEQUENCE_LENGTH,
        FEATURE_COUNT
    ):

        raise HTTPException(
            400,
            f"Expected {SEQUENCE_LENGTH} frames with "
            f"{FEATURE_COUNT} features each. "
            f"Received shape {array.shape}."
        )

    if not np.isfinite(array).all():

        raise HTTPException(
            400,
            "Sequence contains invalid numerical values."
        )

    return array


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "available": True,
        "landmarker": detector is not None,
        "model": model is not None,
        "model_type": "LSTM",
        "dataset_storage": STORAGE,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_count": FEATURE_COUNT,
        "labels": labels
    }


@app.get("/dataset")
def dataset_stats():
    try:
        return get_dataset_stats()
    except Exception as e:
        raise HTTPException(
            503,
            "Could not load dataset stats: " + str(e)
        )


# --------------------------------------------------
# FRAME PROCESSING AND HAND DETECTION
# --------------------------------------------------

@app.post("/frame")
def frame(body: Frame):

    if body.image is None and body.sequence is None:

        raise HTTPException(
            400,
            "Provide an image or a sequence."
        )

    hands = []
    features = None

    if body.image is not None:

        if detector is None:

            raise HTTPException(
                503,
                "MediaPipe hand detector is not available. "
                "Check ml/models/hand_landmarker.task."
            )

        # Decode camera image

        try:

            image_data = body.image.split(",")[-1]

            raw = base64.b64decode(
                image_data,
                validate=True
            )

            img = cv2.imdecode(
                np.frombuffer(raw, np.uint8),
                cv2.IMREAD_COLOR
            )

            if img is None:

                raise ValueError("Could not decode camera image.")

            if img.shape[0] * img.shape[1] > 1280 * 720:

                raise ValueError(
                    "Use an image at most 1280x720."
                )

        except Exception as e:

            raise HTTPException(
                400,
                "Invalid camera image: " + str(e)
            )

        # Convert BGR to RGB

        rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        # Detect hands

        try:

            with lock:

                result = detector.detect(
                    mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )
                )

        except Exception as e:

            print("Hand detection error:", str(e))

            raise HTTPException(
                500,
                "MediaPipe detection failed: " + str(e)
            )

        # Extract landmarks

        hands = [

            [
                [p.x, p.y, p.z]
                for p in hand
            ]

            for hand in result.hand_landmarks

        ]

        # Generate 128 features

        features = normalize(hands)

    prediction = {

        "label": None,

        "confidence": 0.0,

        "hands": hands,

        "features": features,

        "model": model is not None

    }

    # LSTM prediction if a trained model exists

    if body.sequence is not None:

        if model is None:

            raise HTTPException(
                400,
                "Train the LSTM model first."
            )

        sequence = validate_sequence(
            body.sequence
        )

        with lock:

            scores = np.asarray(
                model(
                    np.expand_dims(sequence, axis=0),
                    training=False
                )
            )[0]

        index = int(np.argmax(scores))

        prediction.update({

            "label": labels[index],

            "confidence": float(scores[index])

        })

    return prediction


@app.post("/predict")
def predict_sequence(body: SequencePredict):

    if model is None:

        raise HTTPException(
            400,
            "Train the LSTM model first."
        )

    sequence = validate_sequence(
        body.sequence
    )

    with lock:

        scores = model.predict(
            np.expand_dims(sequence, axis=0),
            verbose=0
        )[0]

    index = int(np.argmax(scores))

    return {
        "label": labels[index],
        "confidence": float(scores[index]),
        "model": True
    }


# --------------------------------------------------
# SAVE TRAINING SEQUENCE
# --------------------------------------------------

@app.post("/sample")
def sample(body: Sample):

    sequence = validate_sequence(
        body.sequence
    )

    record = {

        "sequence": sequence.tolist(),

        "label": body.label,

        "session": body.session,

        "variant": body.variant,

        "palmDirection": body.palmDirection.strip(),

        "fingerPosition": body.fingerPosition.strip(),

        "twoHandContact": body.twoHandContact.strip()

    }

    try:

        with lock:

            save_sequence(record)

    except Exception as e:

        print("Sample saving error:", str(e))

        raise HTTPException(
            503,
            "Could not save gesture sequence: " + str(e)
        )

    print(
        "Sequence saved:",
        body.label,
        "| Session:",
        body.session
    )

    return {

        "saved": True,

        "label": body.label,

        "frames": SEQUENCE_LENGTH,

        "storage": STORAGE

    }


# --------------------------------------------------
# DIGITAL MASKING (180-DEGREE FRAME ROTATION)
# --------------------------------------------------

@app.post("/mask")
def mask_frame(body: MaskFrame):

    encoded = body.image.split(",", 1)[-1]

    try:

        raw = base64.b64decode(encoded)

        arr = np.frombuffer(raw, np.uint8)

        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    except Exception:

        img = None

    if img is None:

        raise HTTPException(400, "Invalid image frame")

    rotated = cv2.rotate(img, cv2.ROTATE_180)

    ok, buf = cv2.imencode(
        ".jpg",
        rotated,
        [int(cv2.IMWRITE_JPEG_QUALITY), 80]
    )

    if not ok:

        raise HTTPException(500, "Could not encode masked frame")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    return {

        "rotated180": True,

        "maskedImage": "data:image/jpeg;base64," + b64

    }


# --------------------------------------------------
# TRAIN LSTM MODEL
# --------------------------------------------------

@app.post("/train")
def training():

    global model, labels

    try:

        with lock:

            report = train()

            reload()

        print("LSTM training completed.")

        return report

    except ValueError as e:

        raise HTTPException(
            400,
            str(e)
        )

    except Exception as e:

        print("Training error:", str(e))

        raise HTTPException(
            500,
            "LSTM training failed: " + str(e)
        )


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

@app.on_event("shutdown")
def shutdown():

    global detector

    if detector is not None:

        detector.close()

        detector = None

    print("MediaPipe detector closed.")
