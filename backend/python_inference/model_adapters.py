from __future__ import annotations

import json
import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

LOGGER = logging.getLogger(__name__)

CANONICAL_CLASSES = ["Normal", "Early", "Moderate", "Severe"]


@dataclass
class PredictionResult:
    probabilities: dict[str, float]
    predicted_class: str
    confidence: float
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "probabilities": self.probabilities,
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


def find_code_root() -> Path:
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "models" / "clinical" / "clinical_model.pkl").exists():
            return parent
    raise FileNotFoundError("Could not find repository root containing models/clinical/clinical_model.pkl")


def normalize_probs(values: np.ndarray) -> np.ndarray:
    probs = np.asarray(values, dtype=np.float64).reshape(-1)
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.clip(probs, 0.0, None)
    total = float(probs.sum())
    if total <= 0:
        return np.full_like(probs, 1.0 / len(probs), dtype=np.float64)
    return probs / total


def result_from_vector(classes: list[str], probs: np.ndarray, metadata: dict[str, Any]) -> PredictionResult:
    probs = normalize_probs(probs)
    idx = int(np.argmax(probs))
    mapped = {label: float(probs[i]) for i, label in enumerate(classes)}
    return PredictionResult(mapped, classes[idx], float(probs[idx]), metadata)


class ClinicalPredictor:
    classes = ["Early", "Moderate", "Severe"]

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = joblib.load(model_path)
        self.feature_order = list(getattr(self.model, "feature_names_in_", []))
        if not self.feature_order:
            raise ValueError("Clinical model does not expose feature_names_in_.")

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": "clinical-v1",
            "model_path": str(self.model_path),
            "runtime": "scikit-learn/joblib",
            "native_predict_proba": hasattr(self.model, "predict_proba"),
            "classes": self.classes,
            "feature_order": self.feature_order,
        }

    def _prepare(self, payload: dict[str, Any]) -> pd.DataFrame:
        height = float(payload.get("height_m") or 0)
        weight = float(payload.get("weight_kg") or 0)
        bmi = payload.get("bmi")
        if bmi in (None, "") and height > 0 and weight > 0:
            bmi = weight / (height * height)
        bmi = float(bmi or 0)
        bmi_category = payload.get("bmi_category") or bmi_category_from_value(bmi)
        row = {
            "age": float(payload.get("age") or 0),
            "bmi": bmi,
            "occupation_risk_level": float(payload.get("occupation_risk_level") or 0),
            "latitude": float(payload.get("latitude") or 0),
            "longitude": float(payload.get("longitude") or 0),
            "elevation_m": float(payload.get("elevation_m") or 0),
            "squat_toilet": int(boolish(payload.get("squat_toilet"))),
            "diet_adequate": int(boolish(payload.get("diet_adequate"))),
            "hypertension": int(boolish(payload.get("hypertension"))),
            "diabetes": int(boolish(payload.get("diabetes"))),
            "sex": int(payload.get("sex") or 0),
            "bmi_category": bmi_category,
            "occupation": payload.get("occupation") or "",
            "topology": payload.get("topology") or "",
            "state": payload.get("state") or "",
            "district": payload.get("district") or "",
        }
        return pd.DataFrame([{key: row[key] for key in self.feature_order}])

    def predict(self, payload: dict[str, Any]) -> PredictionResult:
        return self.predict_proba(payload)

    def predict_proba(self, payload: dict[str, Any]) -> PredictionResult:
        frame = self._prepare(payload)
        eta = float(self.model.predict(frame)[0])
        p_early = 1.0 / (1.0 + math.exp(eta - 2.5))
        p_severe = 1.0 / (1.0 + math.exp(4.0 - eta))
        p_moderate = 1.0 - p_early - p_severe
        return result_from_vector(
            self.classes,
            np.array([p_early, p_moderate, p_severe]),
            {**self.metadata(), "eta": eta, "probability_source": "derived_eta_compatibility_formula"},
        )


class VideoPredictor:
    def __init__(self, model_path: Path, labels_path: Path, mean_path: Path, std_path: Path, task_path: Path):
        self.model_path = model_path
        self.labels_path = labels_path
        self.mean_path = mean_path
        self.std_path = std_path
        self.task_path = task_path
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.classes = [str(x) for x in np.load(labels_path, allow_pickle=True).tolist()]
        self.mean = np.load(mean_path).astype("float32")
        self.std = np.load(std_path).astype("float32")
        self.input_shape = tuple(self.model.input_shape)
        self.sequence_length = int(self.input_shape[1])
        self.feature_dim = int(self.input_shape[2])
        if self.feature_dim != 132:
            raise ValueError(f"Expected 132 pose features, model expects {self.feature_dim}.")
        self._landmarker = None

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": "video-v1",
            "model_path": str(self.model_path),
            "runtime": "TensorFlow/Keras + MediaPipe",
            "classes": self.classes,
            "input_shape": list(self.input_shape),
            "preprocessing": "33 pose landmarks x/y/z/visibility, fixed 150 frames, z-score with train_mean/train_std",
            "sampling_policy": "uniform sampling; zero rows when landmarks are missing",
        }

    def _get_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except Exception as exc:
            raise RuntimeError("MediaPipe is not installed. Install backend/python_inference/requirements.txt locally.") from exc
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.task_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        return self._landmarker

    def _extract_sequence(self, video_path: Path) -> np.ndarray:
        try:
            import cv2
            import mediapipe as mp
        except Exception as exc:
            raise RuntimeError("OpenCV and MediaPipe are required for video inference.") from exc
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError("Could not open uploaded video.")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            raise ValueError("Uploaded video has no readable frames.")
        indices = np.linspace(0, max(frame_count - 1, 0), self.sequence_length).astype(int)
        landmarker = self._get_landmarker()
        sequence: list[np.ndarray] = []
        for frame_idx in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = capture.read()
            if not ok:
                sequence.append(np.zeros(self.feature_dim, dtype="float32"))
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if not result.pose_landmarks:
                sequence.append(np.zeros(self.feature_dim, dtype="float32"))
                continue
            values = []
            for landmark in result.pose_landmarks[0]:
                values.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            sequence.append(np.asarray(values, dtype="float32"))
        capture.release()
        data = np.stack(sequence, axis=0).reshape(1, self.sequence_length, self.feature_dim)
        std = np.where(self.std == 0, 1.0, self.std)
        return ((data - self.mean) / std).astype("float32")

    def predict(self, video_path: Path) -> PredictionResult:
        return self.predict_proba(video_path)

    def predict_proba(self, video_path: Path) -> PredictionResult:
        x = self._extract_sequence(video_path)
        probs = self.model.predict(x, verbose=0)[0]
        return result_from_vector(self.classes, probs, self.metadata())


class XrayPredictor:
    classes = ["0", "1", "2", "3", "4"]

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.input_shape = tuple(self.model.input_shape)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": "xray-v1",
            "model_path": str(self.model_path),
            "runtime": "TensorFlow/Keras",
            "classes": self.classes,
            "input_shape": list(self.input_shape),
            "output_type": "logits_softmaxed_by_adapter",
            "preprocessing": "RGB resize 224x224 + efficientnet_v2.preprocess_input",
        }

    def _prepare(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((224, 224))
            arr = np.asarray(image, dtype="float32")
        arr = tf.keras.applications.efficientnet_v2.preprocess_input(arr)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_path: Path) -> PredictionResult:
        return self.predict_proba(image_path)

    def predict_proba(self, image_path: Path) -> PredictionResult:
        logits = self.model.predict(self._prepare(image_path), verbose=0)[0]
        probs = tf.nn.softmax(logits).numpy()
        return result_from_vector(self.classes, probs, self.metadata())


class FusionPredictor:
    def __init__(self, fusion_path: Path | None = None):
        self.fusion_path = fusion_path
        self.model = None
        if fusion_path and fusion_path.exists():
            self.model = tf.keras.models.load_model(fusion_path, compile=False)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": "fusion-v1" if self.model is not None else "fallback-v1",
            "runtime": "TensorFlow/Keras" if self.model is not None else "weighted fallback",
            "classes": CANONICAL_CLASSES,
            "confidence_note": "max probability is a confidence proxy, not calibrated correctness",
        }

    def build_vector(self, clinical: PredictionResult | None, video: PredictionResult | None, xray: PredictionResult | None) -> np.ndarray:
        values: list[float] = []
        for label in ["Early", "Moderate", "Severe"]:
            values.append(float(clinical.probabilities.get(label, 0.0)) if clinical else 0.0)
        for label in ["Early", "Moderate", "Normal", "Severe"]:
            values.append(float(video.probabilities.get(label, 0.0)) if video else 0.0)
        for label in ["0", "1", "2", "3", "4"]:
            values.append(float(xray.probabilities.get(label, 0.0)) if xray else 0.0)
        values.extend([1.0 if clinical else 0.0, 1.0 if video else 0.0, 1.0 if xray else 0.0])
        values.extend([clinical.confidence if clinical else 0.0, video.confidence if video else 0.0, xray.confidence if xray else 0.0])
        return np.asarray(values, dtype="float32").reshape(1, -1)

    def predict(self, clinical: PredictionResult | None, video: PredictionResult | None, xray: PredictionResult | None) -> PredictionResult:
        vector = self.build_vector(clinical, video, xray)
        if self.model is not None:
            probs = self.model.predict(vector, verbose=0)[0]
            return result_from_vector(CANONICAL_CLASSES, probs, {**self.metadata(), "input_dim": int(vector.shape[1])})
        probs = self._fallback(clinical, video, xray)
        return result_from_vector(CANONICAL_CLASSES, probs, {**self.metadata(), "input_dim": int(vector.shape[1])})

    def _fallback(self, clinical: PredictionResult | None, video: PredictionResult | None, xray: PredictionResult | None) -> np.ndarray:
        scores = {label: 0.0 for label in CANONICAL_CLASSES}
        weights = []
        if clinical:
            weights.append((clinical, 0.45 if video and not xray else 0.2))
        if video:
            weights.append((video, 0.55 if clinical and not xray else 0.3))
        if xray:
            weights.append((xray, 0.5))
        if not weights:
            raise ValueError("At least one modality is required for fusion.")
        total_weight = sum(weight for _, weight in weights) or 1.0
        for result, weight in weights:
            scale = weight / total_weight
            for label, value in canonicalize_probabilities(result).items():
                scores[label] += value * scale
        return np.asarray([scores[label] for label in CANONICAL_CLASSES], dtype="float32")


def canonicalize_probabilities(result: PredictionResult) -> dict[str, float]:
    probs = {label: 0.0 for label in CANONICAL_CLASSES}
    if set(result.probabilities).issubset({"Early", "Moderate", "Severe"}):
        probs.update({k: float(v) for k, v in result.probabilities.items() if k in probs})
    elif set(result.probabilities).issubset({"0", "1", "2", "3", "4"}):
        probs["Normal"] = float(result.probabilities.get("0", 0.0)) + float(result.probabilities.get("1", 0.0))
        probs["Early"] = float(result.probabilities.get("2", 0.0))
        probs["Moderate"] = float(result.probabilities.get("3", 0.0))
        probs["Severe"] = float(result.probabilities.get("4", 0.0))
    else:
        probs.update({k: float(v) for k, v in result.probabilities.items() if k in probs})
    arr = normalize_probs(np.asarray([probs[label] for label in CANONICAL_CLASSES]))
    return {label: float(arr[i]) for i, label in enumerate(CANONICAL_CLASSES)}


def bmi_category_from_value(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return False


def load_predictors() -> dict[str, Any]:
    root = find_code_root()
    model_root = root / "models"
    return {
        "root": root,
        "clinical": ClinicalPredictor(model_root / "clinical" / "clinical_model.pkl"),
        "video": VideoPredictor(
            model_root / "video" / "pose_lstm.keras",
            model_root / "video" / "pose_labels.npy",
            model_root / "video" / "train_mean.npy",
            model_root / "video" / "train_std.npy",
            model_root / "video" / "pose_landmarker_full.task",
        ),
        "xray": XrayPredictor(model_root / "xray" / "xray_model.keras"),
        "fusion": FusionPredictor(model_root / "fusion" / "fusion_model.keras"),
    }
