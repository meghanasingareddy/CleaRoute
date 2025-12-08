from ultralytics import YOLO
import os

model = YOLO("models/CleaRoute.pt")

input_folder = "input"
output_folder = "output"

os.makedirs(input_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

# Check if the input folder is empty
if not os.listdir(input_folder):
    print("The 'input' folder is empty. Please add images to the 'input' folder and run the script again.")
else:
    for file in os.listdir(input_folder):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(input_folder, file)
            results = model(path)
            results[0].save(filename=os.path.join(output_folder, file))

    print("Detection complete. Check the output/ folder.")
