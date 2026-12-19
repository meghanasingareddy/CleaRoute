"""CleaRoute FastAPI backend.

Run with:  uvicorn main:app --reload
Endpoints:
  GET    /                 Health check, model status, DB count
  POST   /analyze          Detect road defects in an uploaded image frame
  GET    /history          List stored inspection history (?source=&order=asc|desc)
  GET    /sources          Summary list of inspected sources
  DELETE /clear_history    Delete all history or a single source (?source=)
"""
import base64
import io
import os
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from core import (
    DB_PATH,
    delete_history,
    fetch_history,
    fetch_sources,
    get_demo_video_path,
    get_model_info,
    init_db,
    pil_to_jpeg_bytes,
    run_detection,
    save_record,
)
from model_utils import load_model

app = FastAPI(
    title="CleaRoute Pro API",
    description="YOLOv8 road defect detection backend (Pothole, Drain Hole, Sewer Cover).",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD MODEL ---
MODEL_PATH = None
MODEL_ERROR = None
try:
    model, MODEL_PATH = load_model()
    print(f"[OK] Successfully loaded model: {MODEL_PATH}")
except Exception as exc:  # server still starts; /analyze returns 503
    model = None
    MODEL_ERROR = str(exc)
    print(f"[WARN] Could not load any YOLO model: {exc}")

init_db(DB_PATH)


@app.get("/")
def home():
    info = get_model_info(model, MODEL_PATH)
    sources = fetch_sources(DB_PATH)
    total_records = sum(s["frames"] for s in sources)
    return {
        "status": "CleaRoute Local Server Online",
        "model_loaded": model is not None,
        "model_error": MODEL_ERROR,
        **info,
        "total_records": total_records,
        "total_sources": len(sources),
        "demo_video_available": get_demo_video_path() is not None,
    }


@app.get("/health")
def health():
    return home()


@app.post("/analyze")
async def analyze_road(
    file: UploadFile = File(...),
    source_name: str = Form("uploaded_image"),
    conf: float = Form(0.25),
    frame_index: int = Form(0),
):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"YOLO model not loaded: {MODEL_ERROR}. "
                "Place best.pt in models/ and restart the server."
            ),
        )

    image_data = await file.read()
    if not image_data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except (UnidentifiedImageError, OSError, ModuleNotFoundError, ImportError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image file: {exc}"
        ) from exc

    det = run_detection(model, image, conf=conf)
    img_str = base64.b64encode(pil_to_jpeg_bytes(det["annotated_image"])).decode(
        "utf-8"
    )

    record_id = None
    timestamp = None
    try:
        record_id, timestamp = save_record(
            source_name=source_name.strip() or "uploaded_image",
            detection_count=det["potholes_found"],
            quality_score=det["road_quality"],
            avg_conf=det["avg_confidence"],
            detections=det["detections"],
            frame_index=frame_index,
            db_path=DB_PATH,
        )
    except Exception as exc:
        print(f"[WARN] DB Error: {exc}")

    return {
        "record_id": record_id,
        "timestamp": timestamp,
        "frame_index": frame_index,
        "potholes_found": det["potholes_found"],
        "road_quality": det["road_quality"],
        "image_base64": img_str,
        "detections": det["detections"],
        "class_counts": det["class_counts"],
        "avg_confidence": det["avg_confidence"],
        "inference_ms": det["inference_ms"],
        "health_score": det["health_score"],
        "grade": det["grade"],
        "severity": det["severity"],
        "bbox_area_pct": det["bbox_area_pct"],
        "image_width": det["image_width"],
        "image_height": det["image_height"],
    }


@app.get("/history")
def get_history(
    source: Optional[str] = Query(default=None),
    order: str = Query(default="asc", pattern="^(asc|desc)$"),
):
    return fetch_history(source=source, order=order, db_path=DB_PATH)


@app.get("/sources")
def get_sources():
    return fetch_sources(db_path=DB_PATH)


@app.delete("/clear_history")
def clear_history(source: Optional[str] = Query(default=None)):
    deleted = delete_history(source=source, db_path=DB_PATH)
    return {
        "message": "History Deleted" if not source else f"Deleted history for '{source}'",
        "deleted_rows": deleted,
    }
