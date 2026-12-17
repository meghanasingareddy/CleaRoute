"""CleaRoute FastAPI backend (ported from CleaRoute-Deploy).

Run with:  uvicorn main:app --reload
Endpoints: GET /, POST /analyze, GET /history, DELETE /clear_history
"""
import base64
import datetime
import io
import os
import sqlite3
from contextlib import closing

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from model_utils import BASE_DIR, load_model

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is in requirements.txt
    cv2 = None

app = FastAPI()

DB_PATH = os.environ.get(
    "CLEAROUTE_DB_PATH", os.path.join(BASE_DIR, "clearoute_local.db")
)

# --- LOAD MODEL ---
# Prefers models/best.pt (custom pothole model), then best.pt,
# then models/CleaRoute.pt; falls back to a downloaded yolov8n.pt.
MODEL_PATH = None
MODEL_ERROR = None
try:
    model, MODEL_PATH = load_model()
    print(f"[OK] Successfully loaded model: {MODEL_PATH}")
except Exception as exc:  # server still starts; /analyze returns 503
    model = None
    MODEL_ERROR = str(exc)
    print(f"[WARN] Could not load any YOLO model: {exc}")


# --- DATABASE SETUP ---
def init_db():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS traffic_data
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  source TEXT,
                  potholes INTEGER,
                  quality TEXT)"""
        )
        conn.commit()


init_db()


@app.get("/")
def home():
    return {
        "status": "CleaRoute Local Server Online",
        "model_path": MODEL_PATH,
        "model_loaded": model is not None,
        "model_error": MODEL_ERROR,
    }


@app.post("/analyze")
async def analyze_road(file: UploadFile = File(...), source_name: str = Form(...)):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"YOLO model not loaded: {MODEL_ERROR}. "
                   "Place best.pt in models/ and restart the server.",
        )

    # 1. Read Image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")

    # 2. Run AI (Confidence 0.25 is standard, adjust if needed)
    results = model(image, conf=0.25)
    result = results[0]

    # 3. Draw Boxes (ultralytics plots in BGR)
    annotated_frame = result.plot()
    if cv2 is not None:
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    else:  # fallback without OpenCV: swap channels with numpy
        annotated_frame_rgb = annotated_frame[:, :, ::-1]
    pil_img = Image.fromarray(annotated_frame_rgb)

    # 4. Convert to Base64
    buff = io.BytesIO()
    pil_img.save(buff, format="JPEG")
    img_str = base64.b64encode(buff.getvalue()).decode("utf-8")

    # 5. Get Stats
    # Note: 'Pothole' is usually class 0 in custom datasets, but we count ALL detections here
    boxes = result.boxes
    detection_count = len(boxes) if boxes is not None else 0
    quality_score = "Bad" if detection_count > 0 else "Good"

    detections = []
    if boxes is not None and detection_count:
        names = result.names or {}
        for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
            detections.append(
                {"label": names.get(int(cls_id), str(int(cls_id))),
                 "confidence": round(float(conf), 3)}
            )

    # 6. Save to Database
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "INSERT INTO traffic_data (timestamp, source, potholes, quality) "
                "VALUES (?, ?, ?, ?)",
                (current_time, source_name, detection_count, quality_score),
            )
            conn.commit()
    except Exception as e:
        print(f"DB Error: {e}")

    return {
        "potholes_found": detection_count,
        "road_quality": quality_score,
        "image_base64": img_str,
        "detections": detections,
    }


@app.get("/history")
def get_history():
    init_db()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT timestamp, source, potholes, quality FROM traffic_data "
            "ORDER BY id DESC"
        ).fetchall()
    return [
        {"time": row[0], "source": row[1], "potholes": row[2], "status": row[3]}
        for row in rows
    ]


@app.delete("/clear_history")
def clear_history():
    init_db()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("DELETE FROM traffic_data")
        conn.commit()
    return {"message": "History Deleted"}
