"""Standalone single-user Streamlit app (no FastAPI backend required).

Supports image inspection, video surveillance, and sample/demo media directly
using the local YOLO model.

For the full client-server system (FastAPI + Streamlit), run:
    uvicorn main:app --reload
    streamlit run dashboard.py
"""
import os
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from core import (
    BrowserVideoWriter,
    get_demo_preview_video_path,
    get_demo_video_path,
    get_model_info,
    get_sample_images,
    pil_to_png_bytes,
    run_detection,
    sanitize_filename,
)
from model_utils import load_model

st.set_page_config(
    page_title="CleaRoute — Standalone Detector",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .cr-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
      }
      .cr-hero h1 { margin: 0; font-size: 1.85rem; font-weight: 800; color: #f8fafc; }
      .cr-hero p { margin: 0.35rem 0 0 0; color: #cbd5e1; font-size: 0.96rem; }
      .cr-pill {
        display: inline-block; padding: 0.22rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 0.45rem; margin-top: 0.6rem;
        background: rgba(56, 189, 248, 0.16); color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.3);
      }
      .cr-badge-bad {
        background: rgba(239, 68, 68, 0.14); color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 0.55rem 0.9rem; border-radius: 10px; font-weight: 700;
      }
      .cr-badge-good {
        background: rgba(34, 197, 94, 0.14); color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
        padding: 0.55rem 0.9rem; border-radius: 10px; font-weight: 700;
      }
      .stMetric {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 0.75rem 0.95rem;
        border-radius: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_model():
    return load_model()


try:
    model, model_path = get_model()
    model_info = get_model_info(model, model_path)
except Exception as exc:
    st.error(
        f"Could not load a YOLO model ({exc}). Place your trained model at "
        "`models/best.pt` (or `models/CleaRoute.pt`) and reload the page."
    )
    st.stop()

classes_str = ", ".join(list(model_info["classes"].values())[:6]) or "Unknown"
if model_info["num_classes"] > 6:
    classes_str += f" (+{model_info['num_classes'] - 6} more)"

st.markdown(
    f"""
    <div class="cr-hero">
      <h1>CleaRoute — Road Defect Detection</h1>
      <p>Standalone local mode · Analyze road images and videos directly with YOLOv8.</p>
      <span class="cr-pill">Model: {model_info['model_name']}</span>
      <span class="cr-pill">Classes: {classes_str}</span>
      <span class="cr-pill">{'Custom Road Model' if model_info['is_custom_model'] else 'COCO Fallback'}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Detection Settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    frame_stride = st.slider("Video frame skip", 1, 15, 5, 1)
    st.divider()
    st.caption(f"**Model Path:** `{model_path}`")
    if not model_info["is_custom_model"]:
        st.warning(
            "Using a non-custom model (COCO classes). Place `best.pt` in `models/` "
            "for pothole/drain/sewer detection."
        )

tab_img, tab_vid = st.tabs(["Image Inspection", "Video / Demo Inspection"])

with tab_img:
    samples = get_sample_images()
    sample_cols = st.columns([3, 1]) if samples else [st.container()]
    with sample_cols[0]:
        uploaded_file = st.file_uploader(
            "Upload a road image",
            type=["jpg", "png", "jpeg", "webp"],
            key="standalone_img_upload",
        )
    selected_sample_path = None
    if samples:
        with sample_cols[1]:
            st.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)
            if st.button("Load Sample Image", width="stretch"):
                st.session_state["standalone_sample_idx"] = (
                    st.session_state.get("standalone_sample_idx", -1) + 1
                ) % len(samples)
                st.session_state["standalone_use_sample"] = True
            if st.session_state.get("standalone_use_sample"):
                idx = st.session_state.get("standalone_sample_idx", 0) % len(samples)
                selected_sample_path = samples[idx][1]
                st.caption(samples[idx][0])

    img = None
    img_name = "image.png"
    if uploaded_file is not None:
        st.session_state["standalone_use_sample"] = False
        img = Image.open(uploaded_file).convert("RGB")
        img_name = uploaded_file.name
    elif selected_sample_path and os.path.isfile(selected_sample_path):
        img = Image.open(selected_sample_path).convert("RGB")
        img_name = os.path.basename(selected_sample_path)

    if img is not None:
        with st.spinner("Running road defect detection..."):
            det = run_detection(model, img, conf=confidence)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Defects Found", det["potholes_found"])
        k2.metric("Road Condition", det["road_quality"])
        k3.metric(
            "Avg Confidence",
            f"{det['avg_confidence'] * 100:.1f}%" if det["detections"] else "—",
        )
        k4.metric("Inference Time", f"{det['inference_ms']:.0f} ms")

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption=f"Original — {img_name}", width="stretch")
        with col2:
            st.image(
                det["annotated_image"],
                caption="Detected Defects",
                width="stretch",
            )

        if det["potholes_found"] > 0:
            st.markdown(
                f"<div class='cr-badge-bad'>{det['potholes_found']} defect(s) detected — Bad Road Condition</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Class": d["label"],
                            "Confidence": round(d["confidence"], 3),
                            "Bounding Box (x1, y1, x2, y2)": str(d["bbox"]),
                        }
                        for d in det["detections"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.markdown(
                "<div class='cr-badge-good'>No defects detected — Good Road Condition</div>",
                unsafe_allow_html=True,
            )

        st.download_button(
            "Download Annotated Image (PNG)",
            data=pil_to_png_bytes(det["annotated_image"]),
            file_name=f"detected_{sanitize_filename(os.path.splitext(img_name)[0])}.png",
            mime="image/png",
        )

with tab_vid:
    demo_path = get_demo_video_path()
    demo_preview = get_demo_preview_video_path()

    uploaded_vid = st.file_uploader(
        "Upload a road video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="standalone_vid_upload",
    )

    if demo_path and st.button("Load Built-in Demo Video"):
        with open(demo_path, "rb") as f:
            st.session_state["standalone_demo_bytes"] = f.read()
        st.session_state["standalone_demo_name"] = os.path.basename(demo_path)
        st.session_state["standalone_demo_preview"] = demo_preview

    video_bytes = None
    video_name = None
    if uploaded_vid is not None:
        video_bytes = uploaded_vid.getvalue()
        video_name = uploaded_vid.name
        st.session_state.pop("standalone_demo_bytes", None)
    elif "standalone_demo_bytes" in st.session_state:
        video_bytes = st.session_state["standalone_demo_bytes"]
        video_name = st.session_state.get("standalone_demo_name", "demo.mp4")

    if video_bytes:
        st.caption(f"Loaded video: **{video_name}** ({len(video_bytes) / 1024:.0f} KB)")
        st.video(
            st.session_state.get("standalone_demo_preview", video_bytes)
            if "standalone_demo_bytes" in st.session_state
            else video_bytes
        )

        if st.button("Start Video Analysis", type="primary"):
            suffix = os.path.splitext(video_name)[1] or ".mp4"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(video_bytes)

            cap = cv2.VideoCapture(tmp_path)
            writer = BrowserVideoWriter(fps=5.0)
            out_path = None
            try:
                if not cap.isOpened():
                    st.error("OpenCV could not open this video file. Try MP4 or WebM.")
                else:
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                    progress = st.progress(0, text="Starting analysis...")
                    c_feed, c_kpi = st.columns([2.2, 1])
                    feed_slot = c_feed.empty()
                    kpi_status = c_kpi.empty()
                    kpi_curr = c_kpi.empty()
                    kpi_unique = c_kpi.empty()

                    idx = 0
                    analyzed = 0
                    prev_cnt = 0
                    unique_total = 0
                    t_start = time.perf_counter()

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        idx += 1
                        if idx % frame_stride != 0 and idx != 1:
                            continue

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        det = run_detection(model, Image.fromarray(rgb), conf=confidence, max_width=960)
                        writer.write_rgb(det["annotated_rgb"])
                        analyzed += 1

                        curr = det["potholes_found"]
                        if curr > prev_cnt:
                            unique_total += curr - prev_cnt
                        prev_cnt = curr

                        feed_slot.image(
                            det["annotated_image"],
                            caption=f"Frame #{idx} · {curr} defect(s) · {det['inference_ms']:.0f} ms",
                            width="stretch",
                        )
                        if curr > 0:
                            kpi_status.error(f"Bad Road — {curr} defect(s)")
                        else:
                            kpi_status.success("Clear Road")
                        kpi_curr.metric("Current Defects", curr)
                        kpi_unique.metric("Est. Unique Defects", unique_total)

                        if total_frames > 0:
                            pct = min(1.0, idx / total_frames)
                            elapsed = time.perf_counter() - t_start
                            progress.progress(
                                pct,
                                text=f"Frame {idx}/{total_frames} · {analyzed} analyzed · {elapsed:.1f}s",
                            )

                    out_path, out_ext = writer.close()
                    progress.progress(1.0, text=f"Complete — {analyzed} frames analyzed")
                    st.success(f"Analysis finished! Estimated unique defects: {unique_total}")
                    if out_path and os.path.isfile(out_path):
                        with open(out_path, "rb") as vf:
                            out_bytes = vf.read()
                        st.markdown("#### Annotated Video Output")
                        st.video(out_bytes)
                        st.download_button(
                            f"Download Annotated Video ({out_ext.lstrip('.').upper()})",
                            data=out_bytes,
                            file_name=f"annotated_{sanitize_filename(os.path.splitext(video_name)[0])}{out_ext}",
                            mime="video/webm" if out_ext == ".webm" else "video/mp4",
                        )
            finally:
                cap.release()
                if writer.writer is not None:
                    writer.close()
                for p in (tmp_path, out_path):
                    if p and os.path.isfile(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
    elif not demo_path:
        st.info("Upload a road video above to start frame-by-frame defect detection.")
