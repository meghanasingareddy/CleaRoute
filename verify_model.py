from ultralytics import YOLO
try:
    model = YOLO("models/CleaRoute.pt")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Failed to load model: {e}")
