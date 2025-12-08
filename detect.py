from ultralytics import YOLO
import os

model = YOLO("models/CleaRoute.pt")

input_folder = "input"
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(input_folder, file)
        results = model(path)
        results[0].save(filename=os.path.join(output_folder, file))

print("Detection complete. Check the output/ folder.")
