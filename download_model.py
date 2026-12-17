"""Download the stock yolov8n.pt backup into models/.

Only used when no custom model (models/best.pt / models/CleaRoute.pt)
exists. Never overwrites an existing custom model — note yolov8n only
knows COCO classes (cars, people, ...), not potholes, so place your
trained best.pt in models/ for real road-defect detection.
"""
import os

from model_utils import MODELS_DIR, resolve_model_path

resolved = resolve_model_path()
if os.path.isfile(resolved):
    print(f"A model already exists at {resolved} — nothing to download.")
else:
    from ultralytics import YOLO

    os.makedirs(MODELS_DIR, exist_ok=True)
    backup_path = os.path.join(MODELS_DIR, "yolov8n.pt")
    YOLO(backup_path)  # ultralytics downloads the weights to this path
    print(f"Backup model downloaded and saved to {backup_path}")
