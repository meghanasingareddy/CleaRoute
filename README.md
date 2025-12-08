# CleaRoute - Road Defect Detection System

This project is a Streamlit dashboard for detecting road defects from images using a YOLO model.

## Folder Structure

```
CleaRoute/
├── models/         # Contains the YOLO model file
├── input/          # Directory for input images for batch processing
├── output/         # Directory for output images after detection
├── .venv/          # Python virtual environment
├── app.py          # The Streamlit web application
├── detect.py       # Script for batch-processing images
└── README.md
```

## Setup and Installation

### 1. Model File
Place your trained YOLO model file, named `CleaRoute.pt`, inside the `models/` directory.

### 2. Dependencies
The required packages have been installed into the `.venv` virtual environment. To install them manually, activate the virtual environment and run:
```bash
pip install streamlit ultralytics opencv-python numpy pillow matplotlib
```

## How to Use

### Running the Streamlit Dashboard
To start the web application, run the following command in your terminal:
```bash
streamlit run app.py
```
This will open a dashboard in your web browser where you can upload an image to see the defect detection results in real-time.

### Running the Batch Detection Script
To process all images in the `input/` folder and save the results in the `output/` folder, run the detection script:
```bash
python detect.py
```
Make sure you have placed images in the `input/` folder before running the script.
