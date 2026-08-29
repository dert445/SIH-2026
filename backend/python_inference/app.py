from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from model_adapters import PredictionResult, load_predictors

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

MAX_VIDEO_BYTES = 80 * 1024 * 1024
MAX_IMAGE_BYTES = 15 * 1024 * 1024
VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime", "application/octet-stream"}
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}

app = FastAPI(title="KOA Local Inference", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: dict[str, Any] = {"ready": False, "predictors": None, "startup_error": None}


@app.on_event("startup")
def startup() -> None:
    try:
        STATE["predictors"] = load_predictors()
        STATE["ready"] = True
        LOGGER.info("KOA local inference models loaded.")
    except Exception as exc:
        STATE["startup_error"] = str(exc)
        LOGGER.exception("Failed to load inference models")


@app.get("/health")
def health() -> dict[str, Any]:
    predictors = STATE.get("predictors") or {}
    model_info = {}
    for key in ["clinical", "video", "xray", "fusion"]:
        predictor = predictors.get(key)
        model_info[key] = predictor.metadata() if predictor else {"available": False}
    return {
        "status": "ok" if STATE["ready"] else "degraded",
        "ready": STATE["ready"],
        "startup_error": STATE["startup_error"],
        "models": model_info,
        "offline_inference": True,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return health()["models"]


@app.post("/predict/full")
async def predict_full(
    patient_id: str = Form("LOCAL_PATIENT"),
    clinical_json: str = Form(...),
    xray_available: bool = Form(False),
    video: UploadFile | None = File(None),
    xray: UploadFile | None = File(None),
) -> dict[str, Any]:
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail=f"Models are not ready: {STATE['startup_error']}")
    predictors = STATE["predictors"]
    try:
        clinical_payload = json.loads(clinical_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="clinical_json must be valid JSON") from exc

    clinical_result = predictors["clinical"].predict_proba(clinical_payload)
    video_result = None
    xray_result = None
    temp_paths: list[Path] = []

    try:
        if video is not None and video.filename:
            temp_video = await save_upload(video, MAX_VIDEO_BYTES, VIDEO_TYPES, suffix=Path(video.filename).suffix or ".webm")
            temp_paths.append(temp_video)
            video_result = predictors["video"].predict_proba(temp_video)
        if xray_available and xray is not None and xray.filename:
            temp_xray = await save_upload(xray, MAX_IMAGE_BYTES, IMAGE_TYPES, suffix=Path(xray.filename).suffix or ".png")
            temp_paths.append(temp_xray)
            xray_result = predictors["xray"].predict_proba(temp_xray)
        fusion_result = predictors["fusion"].predict(clinical_result, video_result, xray_result)
        return build_response(patient_id, clinical_result, video_result, xray_result, fusion_result, xray_available)
    finally:
        for path in temp_paths:
            try:
                path.unlink(missing_ok=True)
            except Exception:
                LOGGER.warning("Could not delete temp upload %s", path)


async def save_upload(upload: UploadFile, max_bytes: int, allowed_types: set[str], suffix: str) -> Path:
    if upload.content_type and upload.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {upload.content_type}")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file is too large for local Android processing")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.close()
    return Path(tmp.name)


def build_response(
    patient_id: str,
    clinical: PredictionResult,
    video: PredictionResult | None,
    xray: PredictionResult | None,
    fusion: PredictionResult,
    xray_requested: bool,
) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "screening_label": "AI-assisted screening result",
        "disclaimer": "This result is not a definitive medical diagnosis.",
        "modalities": {
            "clinical": clinical is not None,
            "video": video is not None,
            "xray": xray is not None,
            "xray_requested": xray_requested,
        },
        "clinical": clinical.as_dict(),
        "video": video.as_dict() if video else None,
        "xray": xray.as_dict() if xray else None,
        "fusion": fusion.as_dict(),
        "evidence_sources": evidence_sources(clinical, video, xray),
    }


def evidence_sources(clinical: PredictionResult | None, video: PredictionResult | None, xray: PredictionResult | None) -> list[str]:
    sources = []
    if clinical:
        sources.append("Clinical risk pattern")
    if video:
        sources.append("Movement pattern")
    if xray:
        sources.append("X-ray structural evidence")
    return sources
