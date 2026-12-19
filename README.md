# 🚧 CleaRoute Pro: AI Road Infrastructure Monitor

**CleaRoute Pro** is an AI-powered road defect detection system built with a custom-trained **YOLOv8** model (`models/best.pt`). It detects **Potholes**, **Drain Holes**, and **Sewer Covers** across single images, CCTV/dashcam videos, webcam snapshots, and batch folders — with live analytics, browser-playable annotated video output, and downloadable PDF/CSV audit reports.

| Component | File | Role |
| --- | --- | --- |
| FastAPI backend | `main.py` | Loads YOLO model, exposes REST API (`POST /analyze`, `GET /history`, `GET /sources`, `DELETE /clear_history`), stores records in SQLite |
| Shared core | `core.py` | DB schema + migration, YOLO inference wrapper, unique-defect tracking, PDF report builder, browser-compatible WebM video writer |
| Streamlit dashboard | `dashboard.py` | Full control-room UI with Image, Video/CCTV, Camera Snapshot, Analytics & Reports, and 1-click Built-in Demo Video |
| Standalone app | `app.py` | Single-file Streamlit image & video detector (no backend required) |
| Demo video generator | `generate_demo_video.py` | Rebuilds `demo/clearoute_demo.webm` and `demo/clearoute_demo.mp4` from `demo/frames/` |
| Batch script | `detect.py` | Processes a folder of images into annotated outputs |

## Built-in Demo Media (Ready to Test)

CleaRoute ships with ready-to-use demo media so anyone testing the project can try every feature in one click:

- **`demo/clearoute_demo.webm`** — Browser-playable dashcam road-inspection video (Clear Road → Potholes → Pothole + Sewer Cover → Clear Road)
- **`demo/clearoute_demo.mp4`** — MP4 copy for manual upload or desktop players
- **`demo/frames/`** — Three clean, watermark-free test scenes (`road_clean.jpg`, `road_potholes.jpg`, `road_mixed_defects.jpg`)

In the dashboard, open **Live Surveillance → Video / CCTV Surveillance** and click **Load Built-in Demo Video** (no hunting for files required!).

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Verify which model loads and its classes:

```bash
python verify_model.py
```

Expected classes for `models/best.pt`:
`{0: 'Drain Hole', 1: 'Pothole', 2: 'Sewer Cover'}`

## How to Run

### Option A — Full Client–Server System (Recommended)

Run **two terminals**:

**Terminal 1 — FastAPI backend:**

```bash
uvicorn main:app --reload
```

**Terminal 2 — Streamlit dashboard:**

```bash
streamlit run dashboard.py
```

> **Tip:** Even if you only start `dashboard.py`, its **Auto (Recommended)** inference engine automatically falls back to the local YOLO model so you can test images, videos, and reports right away.

### Option B — Standalone App (No Backend)

```bash
streamlit run app.py
```

### Option C — Batch Processing

```bash
python create_dirs.py
python detect.py --input input --output output --conf 0.25
```

## Key Features & Fixes

- **Video / CCTV Surveillance Fixed**:
  - Caches uploaded video bytes in session state (prevents empty-read bugs on reruns)
  - Never silently swallows errors — displays clear error messages and stops gracefully on repeated failures
  - Supports MP4, AVI, MOV, MKV, and WEBM with metadata preview (resolution, FPS, duration, frames to analyze)
  - Adjustable confidence threshold, frame stride, max frame width, and frame cap
  - Generates a **browser-playable annotated WebM (VP80)** output video with replay player and download button
- **Analytics & PDF Reports Fixed**:
  - Chronological (`ASC`) ordering fixes backwards unique-defect counting and broken duplicate-timestamp charts
  - Interactive Altair charts (detection timeline, Clear vs Bad split, per-class breakdown)
  - Windows-safe sanitized filenames (no illegal `:` characters) and Latin-1-safe PDF generation
  - Per-source deletion and confirmed clear-all history
- **Camera Snapshot Mode**: Inspect live webcam or mobile camera photos straight from the browser
- **API Enhancements (`main.py`)**:
  - `GET /` & `GET /health` — server health, model metadata, classes, record counts
  - `POST /analyze` — multipart `file`, `source_name`, `conf`, `frame_index`; validates images cleanly (HTTP 400)
  - `GET /history?source=&order=asc|desc` — chronological or newest-first inspection log
  - `GET /sources` — aggregated summary per inspected source
  - `DELETE /clear_history?source=` — delete one source or all history
  - Automatic safe SQLite column migration for legacy `clearoute_local.db` files

## Model Resolution

All entry points resolve the model in this order (`model_utils.py`):

1. `CLEAROUTE_MODEL_PATH` environment variable
2. `models/best.pt` — custom road-defect model (recommended)
3. `best.pt` (repo root)
4. `models/CleaRoute.pt` — fallback model
5. `models/yolov8n.pt` — stock COCO backup (auto-downloaded if nothing else exists)

## Live Deployment (Vercel)

Deployed on Vercel using the **Container Runtime** (`Dockerfile`, `deploy/nginx.conf`, `deploy/start.sh`). A single nginx instance on port `80` serves:

- **Dashboard (Streamlit):** https://clearoute.vercel.app/
- **API (FastAPI):** https://clearoute.vercel.app/api/
  - Health / model info: `GET /api/` and `GET /api/health`
  - Analyze image: `POST /api/analyze` (multipart `file`, `source_name`, `conf`, `frame_index`)
  - History / sources: `GET /api/history`, `GET /api/sources`, `DELETE /api/clear_history`
  - Swagger docs: https://clearoute.vercel.app/api/docs

The container runs `uvicorn main:app` on `127.0.0.1:8000` and `streamlit run dashboard.py` on `127.0.0.1:8501`, with nginx routing `/api/` to FastAPI and `/` to Streamlit. On Vercel, SQLite history is stored at `/tmp/clearoute_local.db`, so it is ephemeral per container instance.

> **Vercel Hobby limits:** request bodies up to 4.5 MB, WebSocket connections capped at 5 minutes (long Streamlit sessions reconnect), and the container scales to zero after about 5 minutes of inactivity.

## Author

**S Meghana Reddy** — B.Tech CSE (AIML), 2024–2028

Learning Java, Python, and Web Development. Interested in AI/ML and building practical, real-world projects.

- GitHub: [@meghanasingareddy](https://github.com/meghanasingareddy)
- Portfolio: [meghanasingareddy-portfolio.vercel.app](https://meghanasingareddy-portfolio.vercel.app/)
