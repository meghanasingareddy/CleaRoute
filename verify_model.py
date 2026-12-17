"""Check which model file will be used and that it loads correctly."""
import os

from model_utils import resolve_model_path

path = resolve_model_path()
print(f"Resolved model path: {path}")
if not os.path.isfile(path):
    print("[ERROR] Model file not found. Place your trained model at "
          "models/best.pt (or models/CleaRoute.pt), or run "
          "python download_model.py for the yolov8n backup.")
    raise SystemExit(1)

from ultralytics import YOLO

try:
    model = YOLO(path)
    print("[OK] Model loaded successfully!")
    print(f"Classes: {model.names}")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    raise SystemExit(1)
