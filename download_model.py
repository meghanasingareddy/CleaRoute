import os
import shutil
from ultralytics import YOLO

# Define the model directory and the model path
model_dir = "models"
model_path = os.path.join(model_dir, "CleaRoute.pt")
downloaded_model_path = "yolov8n.pt"

# Create the model directory if it doesn't exist
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# Download the yolov8n.pt model to the current directory
if not os.path.exists(downloaded_model_path):
    YOLO(downloaded_model_path)

# Move the downloaded model to the desired path
if os.path.exists(downloaded_model_path):
    shutil.move(downloaded_model_path, model_path)
    print(f"Model downloaded and saved to {model_path}")
else:
    # if the model already exists at the destination, we don't need to do anything
    if not os.path.exists(model_path):
        print(f"Error: {downloaded_model_path} not found.")

