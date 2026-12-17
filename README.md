# 🚧 CleaRoute Pro: AI Infrastructure Monitor

**CleaRoute** is an AI-powered system that detects road defects (potholes) with a custom-trained **YOLOv8** model. It can analyze single images, simulate CCTV video feeds, track unique defects over time, store results in a local database, and generate PDF audit reports.

This project merges the original single-file Streamlit app with the **CleaRoute-Deploy** client–server system:

| Component | File | Role |
| --- | --- | --- |
| FastAPI backend | `main.py` | Loads the YOLO model, runs detection (`POST /analyze`), stores history in SQLite (`clearoute_local.db`) |
| Streamlit dashboard | `dashboard.py` | Live image / CCTV-video analysis, analytics charts, PDF reports |
| Standalone app | `app.py` | Single-image detection without the backend (original mode) |
| Batch script | `detect.py` | Processes a folder of images into annotated outputs |

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![AI](https://img.shields.io/badge/AI-YOLOv8-green)
![Backend](https://img.shields.io/badge/Backend-FastAPI-teal)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)

## Folder Structure

```
CleaRoute/
├── models/
│   ├── best.pt            # Custom pothole model (from CleaRoute-Deploy)
│   └── CleaRoute.pt       # Original local model (fallback)
├── input/                 # Batch images for detect.py
├── output/                # Annotated results from detect.py
├── main.py                # FastAPI backend
├── dashboard.py           # Streamlit dashboard (talks to main.py)
├── app.py                 # Standalone Streamlit app (no backend needed)
├── detect.py              # Batch detection script
├── model_utils.py         # Shared model-path resolution
├── download_model.py      # Downloads yolov8n.pt backup if no model exists
├── verify_model.py        # Checks the resolved model loads + lists classes
├── create_dirs.py         # Creates input/ and output/
├── requirements.txt
└── README.md
```

## Model Resolution

All entry points resolve the model in this order (`model_utils.py`):

1. `CLEAROUTE_MODEL_PATH` environment variable
2. `models/best.pt` — the custom model from CleaRoute-Deploy
3. `best.pt` (repo root layout from CleaRoute-Deploy)
4. `models/CleaRoute.pt` — the original local model
5. `models/yolov8n.pt` — stock backup, auto-downloaded if nothing else exists
   (⚠️ yolov8n only knows COCO classes — cars/people, **not** potholes)

Verify what will be loaded:

```bash
python verify_model.py
```

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## How to Run

### Option A — Full system (backend + dashboard, recommended)

Because this is a client–server architecture, run **two terminals**:

**Terminal 1 — backend (the brain):**

```bash
uvicorn main:app --reload
```

**Terminal 2 — dashboard (the interface):**

```bash
streamlit run dashboard.py
```

Then, in the browser:

1. **Live Surveillance tab** — upload an image, or upload an `.mp4` under
   *CCTV Simulation* and click **▶️ START ANALYSIS**. Annotated frames appear
   in real time and the *Total Unique* counter only increases when new
   defects appear.
2. **Analytics & Report tab** — view the per-source detection timeline,
   unique-defect count, and download a PDF audit report for each source.
   *🗑️ Clear Data* wipes the stored history.

Backend API: `GET /` (health), `POST /analyze` (multipart `file` +
`source_name`), `GET /history`, `DELETE /clear_history`. Database:
`clearoute_local.db` (SQLite, created automatically; override with
`CLEAROUTE_DB_PATH`). Backend URL for the dashboard defaults to
`http://127.0.0.1:8000` and can be overridden with `CLEAROUTE_API_URL`.

### Option B — Standalone app (no backend)

```bash
streamlit run app.py
```

Upload a road image to see detections and a per-class confidence table.
Use the slider to adjust the confidence threshold (default 0.25).

### Option C — Batch processing

```bash
python create_dirs.py   # once, creates input/ and output/
python detect.py        # processes input/*.jpg|png into output/
# optional: python detect.py --input <folder> --output <folder> --conf 0.4
```

## Troubleshooting

- **`Connection Refused` / "Ensure backend is running on Port 8000"** —
  the dashboard needs Terminal 1 (`uvicorn main:app`) running first.
- **`Address already in use`** — a previous backend instance is still
  running; close old terminals and retry.
- **Detects cars/people instead of potholes** — `best.pt` is missing, so
  the stock yolov8n fallback was loaded. Run `python verify_model.py` and
  place the custom model at `models/best.pt`.
- **`/analyze` returns 503** — no model could be loaded; see the server
  terminal for the exact error.

## Credits

Client–server system (`main.py`, `dashboard.py`, `models/best.pt`, PDF
reporting) ported from [CleaRoute-Deploy](https://github.com/meghanasingareddy/CleaRoute-Deploy),
merged with this project's original standalone app and batch script.
