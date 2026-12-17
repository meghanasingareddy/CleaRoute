"""Shared YOLO model resolution for all CleaRoute entry points.

Resolution order:
1. Explicit path passed by the caller
2. CLEAROUTE_MODEL_PATH environment variable
3. models/best.pt        (custom model from CleaRoute-Deploy)
4. best.pt               (custom model at repo root, reference layout)
5. models/CleaRoute.pt   (original local model)
6. models/yolov8n.pt / yolov8n.pt (downloadable backup, COCO classes)
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
ENV_VAR = "CLEAROUTE_MODEL_PATH"

CANDIDATE_PATHS = (
    os.path.join(MODELS_DIR, "best.pt"),
    os.path.join(BASE_DIR, "best.pt"),
    os.path.join(MODELS_DIR, "CleaRoute.pt"),
    os.path.join(MODELS_DIR, "yolov8n.pt"),
    os.path.join(BASE_DIR, "yolov8n.pt"),
)

# Location reported when no model exists yet (matches the original layout).
DEFAULT_MODEL_PATH = CANDIDATE_PATHS[2]


def resolve_model_path(explicit=None):
    """Return the model path to use. Falls back to models/CleaRoute.pt
    when nothing exists yet, so callers can show a helpful message."""
    if explicit:
        return explicit
    env_path = os.environ.get(ENV_VAR)
    if env_path:
        return env_path
    for path in CANDIDATE_PATHS:
        if os.path.isfile(path):
            return path
    return DEFAULT_MODEL_PATH


def load_model(explicit=None):
    """Load the resolved YOLO model. Returns (model, path_used).

    If no custom model is found, downloads the stock yolov8n.pt backup
    into models/ (same fallback as CleaRoute-Deploy, but without
    overwriting any existing custom model).
    """
    from ultralytics import YOLO

    path = resolve_model_path(explicit)
    if os.path.isfile(path):
        return YOLO(path), path

    backup_path = os.path.join(MODELS_DIR, "yolov8n.pt")
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[WARN] No custom model found at '{path}'. Downloading stock "
          f"yolov8n.pt backup to '{backup_path}' (COCO classes only)...")
    return YOLO(backup_path), backup_path
