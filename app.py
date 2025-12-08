import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("CleaRoute – Road Defect Detection Dashboard")

model = YOLO("models/CleaRoute.pt")

uploaded_file = st.file_uploader("Upload a road image", type=["jpg","png","jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    results = model(img)
    results_img = results[0].plot()

    st.image(results_img, caption="Detected Defects", use_column_width=True)
