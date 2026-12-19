"""CleaRoute Pro Streamlit Dashboard — AI Road Infrastructure Monitor.

Run alongside the FastAPI backend (recommended):
    uvicorn main:app --reload          # terminal 1
    streamlit run dashboard.py         # terminal 2

Or run dashboard.py alone and switch the sidebar Inference Engine to
"Local Direct (no backend)" to test images, videos, and reports directly.

Backend URL can be overridden with CLEAROUTE_API_URL.
"""
import base64
import hashlib
import io
import os
import tempfile
import time
from collections import Counter

import altair as alt
import cv2
import pandas as pd
import requests
import streamlit as st
from PIL import Image

from core import (
    DB_PATH,
    BrowserVideoWriter,
    aggregate_class_counts,
    calculate_unique_potholes,
    delete_history,
    fetch_history,
    generate_pdf,
    get_demo_preview_video_path,
    get_demo_video_path,
    get_model_info,
    get_sample_images,
    pil_to_jpeg_bytes,
    pil_to_png_bytes,
    run_detection,
    sanitize_filename,
    save_record,
)
from model_utils import load_model

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="CleaRoute Pro — Road Defect Monitor",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.environ.get("CLEAROUTE_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_URL = f"{API_BASE}/analyze"
HISTORY_URL = f"{API_BASE}/history"
CLEAR_URL = f"{API_BASE}/clear_history"
HEALTH_URL = f"{API_BASE}/health"

# --- CUSTOM THEME CSS ---
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
      }
      .cr-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 52%, #0c4a6e 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 18px;
        padding: 1.45rem 1.85rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.35);
        color: #f8fafc;
      }
      .cr-hero-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.75rem;
      }
      .cr-hero h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
      }
      .cr-hero p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
      }
      .cr-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.85rem;
      }
      .cr-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(15, 23, 42, 0.55);
        color: #e2e8f0;
      }
      .cr-pill-green {
        border-color: rgba(74, 222, 128, 0.4);
        background: rgba(22, 163, 74, 0.18);
        color: #86efac;
      }
      .cr-pill-amber {
        border-color: rgba(251, 191, 36, 0.4);
        background: rgba(217, 119, 6, 0.2);
        color: #fde68a;
      }
      .cr-pill-red {
        border-color: rgba(248, 113, 113, 0.4);
        background: rgba(220, 38, 38, 0.2);
        color: #fca5a5;
      }
      .cr-pill-blue {
        border-color: rgba(56, 189, 248, 0.4);
        background: rgba(14, 165, 233, 0.18);
        color: #7dd3fc;
      }
      .cr-card {
        background: rgba(30, 41, 59, 0.42);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
      }
      .cr-card h4 {
        margin: 0 0 0.3rem 0;
        font-size: 0.95rem;
        font-weight: 700;
      }
      .cr-card p {
        margin: 0;
        font-size: 0.86rem;
        opacity: 0.85;
      }
      .cr-status-bad {
        background: linear-gradient(90deg, rgba(220, 38, 38, 0.18), rgba(153, 27, 27, 0.08));
        border: 1px solid rgba(248, 113, 113, 0.42);
        color: #fca5a5;
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        font-size: 0.96rem;
        margin: 0.6rem 0;
      }
      .cr-status-good {
        background: linear-gradient(90deg, rgba(22, 163, 74, 0.18), rgba(21, 128, 61, 0.08));
        border: 1px solid rgba(74, 222, 128, 0.42);
        color: #86efac;
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        font-size: 0.96rem;
        margin: 0.6rem 0;
      }
      .cr-class-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.45rem 0 0.75rem 0;
      }
      .cr-class-chip {
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #bae6fd;
        border-radius: 8px;
        padding: 0.25rem 0.65rem;
        font-size: 0.82rem;
        font-weight: 600;
      }
      div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        padding: 0.6rem 1.05rem;
      }
      .cr-demo-box {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.13), rgba(99, 102, 241, 0.09));
        border: 1px dashed rgba(56, 189, 248, 0.45);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.85rem;
      }
      .cr-muted {
        font-size: 0.82rem;
        opacity: 0.78;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- HELPERS ---
def decode_image(base64_string):
    return Image.open(io.BytesIO(base64.b64decode(base64_string))).convert("RGB")


def check_backend_health(timeout=1.8):
    try:
        r = requests.get(HEALTH_URL, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        # Fallback for legacy main.py without /health
        r2 = requests.get(f"{API_BASE}/", timeout=timeout)
        if r2.status_code == 200:
            return r2.json()
    except Exception:
        return None
    return None


@st.cache_resource(show_spinner="Loading local YOLO model...")
def get_local_model():
    return load_model()


def analyze_via_backend(image_bytes, source_name, conf=0.25, frame_index=0, timeout=90):
    files = {"file": ("frame.jpg", image_bytes, "image/jpeg")}
    payload = {
        "source_name": source_name,
        "conf": str(round(float(conf), 2)),
        "frame_index": str(int(frame_index)),
    }
    resp = requests.post(API_URL, files=files, data=payload, timeout=timeout)
    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:
            pass
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
    data = resp.json()
    annotated = decode_image(data["image_base64"])
    return {
        "annotated_image": annotated,
        "annotated_rgb": None,
        "potholes_found": int(data.get("potholes_found", 0)),
        "road_quality": data.get("road_quality", "Good"),
        "detections": data.get("detections", []),
        "class_counts": data.get("class_counts", {}),
        "avg_confidence": float(data.get("avg_confidence", 0.0)),
        "inference_ms": float(data.get("inference_ms", 0.0)),
        "timestamp": data.get("timestamp", ""),
        "record_id": data.get("record_id"),
    }


def analyze_frame(image_bytes, source_name, conf, frame_index, use_local):
    if use_local:
        model, _path = get_local_model()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        det = run_detection(model, pil_img, conf=conf, max_width=960)
        rec_id, ts = save_record(
            source_name=source_name,
            detection_count=det["potholes_found"],
            quality_score=det["road_quality"],
            avg_conf=det["avg_confidence"],
            detections=det["detections"],
            frame_index=frame_index,
            db_path=DB_PATH,
        )
        det["record_id"] = rec_id
        det["timestamp"] = ts
        return det
    return analyze_via_backend(
        image_bytes, source_name=source_name, conf=conf, frame_index=frame_index
    )


def load_history_records(use_local):
    if use_local:
        return fetch_history(order="asc", db_path=DB_PATH), None
    try:
        r = requests.get(HISTORY_URL, params={"order": "asc"}, timeout=10)
        r.raise_for_status()
        return r.json(), None
    except Exception as exc:
        # Fallback to direct SQLite read so history still works if backend restarts
        try:
            return fetch_history(order="asc", db_path=DB_PATH), f"Showing local DB (API offline: {exc})"
        except Exception:
            return [], str(exc)


def clear_history_records(use_local, source=None):
    if use_local:
        return delete_history(source=source, db_path=DB_PATH)
    params = {"source": source} if source else {}
    r = requests.delete(CLEAR_URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json().get("deleted_rows", 0)


def probe_video_metadata(video_bytes, suffix=".mp4"):
    """Write bytes to a temp file and return video metadata dict."""
    fd, tmp_path = tempfile.mkstemp(prefix="clearoute_probe_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(video_bytes)
        cap = cv2.VideoCapture(tmp_path)
        try:
            if not cap.isOpened():
                return None
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
            duration = (total / fps) if (fps > 0 and total > 0) else 0.0
            return {
                "width": width,
                "height": height,
                "fps": fps,
                "total_frames": total,
                "duration_sec": duration,
            }
        finally:
            cap.release()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def render_class_chips(class_counts):
    if not class_counts:
        return
    chips = "".join(
        f"<span class='cr-class-chip'>{cls}: <b>{cnt}</b></span>"
        for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1])
    )
    st.markdown(f"<div class='cr-class-row'>{chips}</div>", unsafe_allow_html=True)


def render_image_result(original_pil, orig_name, res):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Defects Detected", res["potholes_found"])
    k2.metric("Road Condition", "Bad Road" if res["potholes_found"] > 0 else "Clear Road")
    k3.metric(
        "Avg Confidence",
        f"{res['avg_confidence'] * 100:.1f}%" if res["detections"] else "—",
    )
    k4.metric("Inference Time", f"{res['inference_ms']:.0f} ms")

    if res["potholes_found"] > 0:
        st.markdown(
            f"<div class='cr-status-bad'>🛑 {res['potholes_found']} road defect(s) detected — Maintenance inspection recommended</div>",
            unsafe_allow_html=True,
        )
        render_class_chips(res["class_counts"])
    else:
        st.markdown(
            "<div class='cr-status-good'>✅ No road defects detected — Road surface looks clear</div>",
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.image(original_pil, caption=f"Original · {orig_name}", width="stretch")
    with c2:
        st.image(
            res["annotated_image"],
            caption="AI Annotated Result",
            width="stretch",
        )

    if res["detections"]:
        with st.expander("Detection Details & Bounding Boxes", expanded=True):
            det_rows = [
                {
                    "Class": d.get("label", "unknown"),
                    "Confidence": float(d.get("confidence", 0.0)),
                    "Box (x1, y1, x2, y2)": ", ".join(str(v) for v in d.get("bbox", [])),
                }
                for d in res["detections"]
            ]
            st.dataframe(
                pd.DataFrame(det_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.3f"
                    )
                },
            )

    safe_base = sanitize_filename(os.path.splitext(orig_name)[0])
    st.download_button(
        "Download Annotated Image (PNG)",
        data=pil_to_png_bytes(res["annotated_image"]),
        file_name=f"clearoute_{safe_base}.png",
        mime="image/png",
    )


# --- CHECK BACKEND & SIDEBAR ---
backend_health = check_backend_health()
backend_online = backend_health is not None and backend_health.get("model_loaded", True)

with st.sidebar:
    st.markdown("## 🚧 CleaRoute Pro")
    st.caption("AI Road Infrastructure Monitor")

    engine_choice = st.radio(
        "Inference Engine",
        ["Auto (Recommended)", "FastAPI Backend", "Local Direct (No Backend)"],
        index=0,
        help="Auto uses the FastAPI server when running, or falls back directly to the local YOLO model so you can test with a single command.",
    )

    if engine_choice == "FastAPI Backend":
        use_local = False
    elif engine_choice == "Local Direct (No Backend)":
        use_local = True
    else:
        use_local = not backend_online

    if use_local:
        try:
            _m, _p = get_local_model()
            active_info = get_model_info(_m, _p)
            active_status_label = "Local Direct Engine"
            active_status_ok = True
        except Exception as exc:
            active_info = {"model_name": "Unavailable", "classes": {}, "is_custom_model": False, "model_path": str(exc)}
            active_status_label = "Model Error"
            active_status_ok = False
    else:
        if backend_health:
            active_info = {
                "model_name": backend_health.get("model_name") or os.path.basename(backend_health.get("model_path") or "best.pt"),
                "model_path": backend_health.get("model_path", ""),
                "classes": backend_health.get("classes", {}),
                "is_custom_model": backend_health.get("is_custom_model", True),
            }
            active_status_label = "FastAPI Online" if backend_online else "Model Missing"
            active_status_ok = backend_online
        else:
            active_info = {"model_name": "Offline", "model_path": API_BASE, "classes": {}, "is_custom_model": False}
            active_status_label = "FastAPI Offline"
            active_status_ok = False

    if active_status_ok:
        st.success(f"**{active_status_label}**\n\nModel: `{active_info['model_name']}`")
    else:
        st.error(f"**{active_status_label}**\n\nStart server: `uvicorn main:app --reload`")

    if st.button("Refresh Server Status", width="stretch"):
        st.rerun()

    st.divider()
    st.markdown("### Detection Controls")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Lower detects more candidate defects; higher reduces false positives.",
    )
    frame_stride = st.slider(
        "Video Frame Skip (Stride)",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        help="Analyze 1 out of every N video frames for smooth playback speed.",
    )
    max_video_width = st.selectbox(
        "Video Analysis Width (px)",
        options=[640, 800, 960, 1280],
        index=2,
        help="Resizing frames before YOLO inference speeds up CPU processing significantly.",
    )
    max_frames_cap = st.number_input(
        "Max Analyzed Frames (0 = all)",
        min_value=0,
        max_value=2000,
        value=0,
        step=25,
        help="Limit analysis length when testing very long videos.",
    )

    st.divider()
    st.caption(f"API: `{API_BASE}`")
    if active_info.get("classes"):
        cls_names = list(active_info["classes"].values())
        st.caption("Classes: " + ", ".join(cls_names[:6]) + (f" (+{len(cls_names)-6})" if len(cls_names) > 6 else ""))
    if engine_choice == "Auto (Recommended)" and not backend_online:
        st.info("FastAPI isn't running, so Auto mode is using the Local Direct YOLO engine seamlessly.")

# --- HERO HEADER ---
pill_status_cls = "cr-pill-green" if active_status_ok else "cr-pill-red"
pill_model_cls = "cr-pill-blue" if active_info.get("is_custom_model") else "cr-pill-amber"
demo_vid_path = get_demo_video_path()
demo_preview_path = get_demo_preview_video_path()

if backend_health and not use_local:
    total_rec_pill = f"DB Records: {backend_health.get('total_records', 0)}"
else:
    try:
        total_rec_pill = f"DB Records: {len(fetch_history(db_path=DB_PATH))}"
    except Exception:
        total_rec_pill = "DB Ready"

st.markdown(
    f"""
    <div class="cr-hero">
      <div class="cr-hero-top">
        <div>
          <h1>🚧 CleaRoute Pro</h1>
          <p>AI-powered road infrastructure surveillance · Real-time detection for potholes, drain holes &amp; sewer covers</p>
        </div>
      </div>
      <div class="cr-pills">
        <span class="cr-pill {pill_status_cls}">● {active_status_label}</span>
        <span class="cr-pill {pill_model_cls}">Model: {active_info['model_name']}</span>
        <span class="cr-pill">Conf ≥ {conf_threshold:.2f}</span>
        <span class="cr-pill">{total_rec_pill}</span>
        <span class="cr-pill {'cr-pill-green' if demo_vid_path else 'cr-pill-amber'}">{'Demo Video Ready' if demo_vid_path else 'No Demo Video'}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if engine_choice == "FastAPI Backend" and not backend_online:
    st.warning(
        f"Could not connect to FastAPI backend at `{API_BASE}`. "
        "Start it with `uvicorn main:app --reload`, or switch Inference Engine in the sidebar to **Auto (Recommended)**."
    )

# --- TABS ---
tab_live, tab_reports, tab_guide = st.tabs(
    ["🔴 Live Surveillance", "📊 Analytics & Reports", "🧭 Test Guide & System"]
)

# ===========================================================================
# TAB 1: LIVE SURVEILLANCE
# ===========================================================================
with tab_live:
    source_type = st.radio(
        "Inspection Mode",
        ["Video / CCTV Surveillance", "Upload Image", "Camera Snapshot"],
        horizontal=True,
    )

    # -----------------------------------------------------------------------
    # MODE A: VIDEO / CCTV SURVEILLANCE
    # -----------------------------------------------------------------------
    if source_type == "Video / CCTV Surveillance":
        st.markdown("### CCTV / Dashcam Video Analysis")

        col_up, col_demo = st.columns([2.2, 1.3])
        with col_up:
            video_file = st.file_uploader(
                "Upload a road video (MP4, AVI, MOV, MKV, WEBM)",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                key="cctv_uploader",
            )
            if video_file is not None:
                raw = video_file.getvalue()
                vhash = hashlib.md5(raw).hexdigest()
                if st.session_state.get("active_video_hash") != vhash:
                    st.session_state["active_video_bytes"] = raw
                    st.session_state["active_video_name"] = video_file.name
                    st.session_state["active_video_hash"] = vhash
                    st.session_state["active_video_is_demo"] = False
                    st.session_state.pop("video_analysis_summary", None)

        with col_demo:
            st.markdown(
                """
                <div class="cr-demo-box">
                  <b>Testing the project?</b><br/>
                  <span class="cr-muted">Load the built-in road inspection demo video (clean road → potholes → manhole &amp; drain grate) in one click.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if demo_vid_path:
                if st.button("🎬 Load Built-in Demo Video", width="stretch", type="secondary"):
                    with open(demo_vid_path, "rb") as df_in:
                        demo_bytes = df_in.read()
                    st.session_state["active_video_bytes"] = demo_bytes
                    st.session_state["active_video_name"] = os.path.basename(demo_vid_path)
                    st.session_state["active_video_hash"] = hashlib.md5(demo_bytes).hexdigest()
                    st.session_state["active_video_is_demo"] = True
                    st.session_state.pop("video_analysis_summary", None)
                    st.rerun()
            else:
                st.caption("No demo video found in `demo/`. Run `python generate_demo_video.py`.")

        active_bytes = st.session_state.get("active_video_bytes")
        active_name = st.session_state.get("active_video_name")

        if active_bytes and active_name:
            suffix = os.path.splitext(active_name)[1] or ".mp4"
            meta = probe_video_metadata(active_bytes, suffix=suffix)

            if meta is None:
                st.error(
                    f"Could not decode **{active_name}** with OpenCV. "
                    "Please try a standard MP4 (H.264/MPEG-4) or WebM file."
                )
            else:
                est_samples = max(
                    1,
                    (meta["total_frames"] // frame_stride + (1 if meta["total_frames"] % frame_stride else 0))
                    if meta["total_frames"] > 0
                    else 0,
                )
                if max_frames_cap > 0 and est_samples > max_frames_cap:
                    est_samples = max_frames_cap

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Video File", active_name[:18] + ("…" if len(active_name) > 18 else ""))
                m2.metric("Resolution", f"{meta['width']}×{meta['height']}")
                m3.metric("FPS", f"{meta['fps']:.1f}" if meta["fps"] else "—")
                m4.metric("Duration", f"{meta['duration_sec']:.1f}s" if meta["duration_sec"] else "—")
                m5.metric("Frames to Analyze", f"~{est_samples}" if est_samples else "Auto")

                with st.expander("Source Video Preview", expanded=True):
                    if st.session_state.get("active_video_is_demo") and demo_preview_path:
                        with open(demo_preview_path, "rb") as pv:
                            st.video(pv.read())
                    else:
                        st.video(active_bytes)

                run_col, clear_col = st.columns([2, 1])
                with run_col:
                    start_clicked = st.button(
                        "▶️ Start Video Analysis",
                        type="primary",
                        width="stretch",
                        disabled=not active_status_ok,
                    )
                with clear_col:
                    if st.button("Clear Loaded Video", width="stretch"):
                        for k in (
                            "active_video_bytes",
                            "active_video_name",
                            "active_video_hash",
                            "active_video_is_demo",
                            "video_analysis_summary",
                        ):
                            st.session_state.pop(k, None)
                        st.rerun()

                if start_clicked:
                    fd, tmp_in = tempfile.mkstemp(prefix="clearoute_in_", suffix=suffix)
                    with os.fdopen(fd, "wb") as f:
                        f.write(active_bytes)

                    cap = cv2.VideoCapture(tmp_in)
                    out_fps = max(2.0, min(12.0, (meta["fps"] / frame_stride) if meta["fps"] else 5.0))
                    writer = BrowserVideoWriter(fps=out_fps)
                    out_path = None
                    out_ext = ".webm"

                    source_tag = f"CCTV: {active_name}"
                    progress_bar = st.progress(0.0, text="Initializing video analysis...")
                    live_left, live_right = st.columns([2.2, 1])
                    with live_left:
                        frame_slot = st.empty()
                        chart_slot = st.empty()
                    with live_right:
                        status_slot = st.empty()
                        kpi_curr = st.empty()
                        kpi_unique = st.empty()
                        kpi_speed = st.empty()
                        classes_slot = st.empty()
                        err_slot = st.empty()

                    total_video_frames = meta["total_frames"]
                    frame_idx = 0
                    analyzed_count = 0
                    prev_count = 0
                    unique_total = 0
                    bad_frames = 0
                    peak_defects = 0
                    consecutive_errors = 0
                    total_errors = 0
                    all_class_counts = Counter()
                    timeline_rows = []
                    t_start = time.perf_counter()

                    try:
                        if not cap.isOpened():
                            st.error("Failed to open video stream for processing.")
                        else:
                            while cap.isOpened():
                                ret, frame_bgr = cap.read()
                                if not ret:
                                    break
                                frame_idx += 1

                                # Process frame 1 and every Nth frame
                                if frame_idx != 1 and (frame_idx % frame_stride != 0):
                                    continue
                                if max_frames_cap > 0 and analyzed_count >= max_frames_cap:
                                    break

                                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                pil_frame = Image.fromarray(frame_rgb)
                                if pil_frame.width > max_video_width:
                                    ratio = max_video_width / float(pil_frame.width)
                                    pil_frame = pil_frame.resize(
                                        (int(max_video_width), max(1, int(pil_frame.height * ratio))),
                                        Image.Resampling.LANCZOS,
                                    )
                                jpg_bytes = pil_to_jpeg_bytes(pil_frame, quality=85)

                                try:
                                    res = analyze_frame(
                                        jpg_bytes,
                                        source_name=source_tag,
                                        conf=conf_threshold,
                                        frame_index=frame_idx,
                                        use_local=use_local,
                                    )
                                    consecutive_errors = 0
                                except Exception as exc:
                                    consecutive_errors += 1
                                    total_errors += 1
                                    err_slot.error(f"Frame #{frame_idx} error: {exc}")
                                    if consecutive_errors >= 3:
                                        st.error(
                                            "Stopped video analysis after 3 consecutive errors. "
                                            f"Last error: `{exc}`"
                                        )
                                        break
                                    continue

                                analyzed_count += 1
                                curr = res["potholes_found"]
                                if curr > 0:
                                    bad_frames += 1
                                if curr > peak_defects:
                                    peak_defects = curr
                                if curr > prev_count:
                                    unique_total += curr - prev_count
                                prev_count = curr

                                for cls_k, cls_v in res["class_counts"].items():
                                    all_class_counts[cls_k] += cls_v

                                # Write annotated frame to output video
                                import numpy as np
                                out_rgb = (
                                    res["annotated_rgb"]
                                    if res["annotated_rgb"] is not None
                                    else np.array(res["annotated_image"])
                                )
                                writer.write_rgb(out_rgb)

                                elapsed = max(0.001, time.perf_counter() - t_start)
                                proc_fps = analyzed_count / elapsed

                                timeline_rows.append(
                                    {
                                        "Frame": frame_idx,
                                        "Defects": curr,
                                        "Status": "Bad" if curr > 0 else "Good",
                                        "Avg Confidence": res["avg_confidence"],
                                        "Classes": ", ".join(
                                            f"{k}:{v}" for k, v in res["class_counts"].items()
                                        )
                                        or "-",
                                    }
                                )

                                frame_slot.image(
                                    res["annotated_image"],
                                    caption=(
                                        f"Frame #{frame_idx} · {curr} defect(s) · "
                                        f"{res['inference_ms']:.0f} ms inference"
                                    ),
                                    width="stretch",
                                )

                                if curr > 0:
                                    status_slot.markdown(
                                        f"<div class='cr-status-bad'>🛑 Bad Road · {curr} defect(s)</div>",
                                        unsafe_allow_html=True,
                                    )
                                else:
                                    status_slot.markdown(
                                        "<div class='cr-status-good'>✅ Clear Road</div>",
                                        unsafe_allow_html=True,
                                    )
                                kpi_curr.metric("Defects in Frame", curr)
                                kpi_unique.metric("Est. Unique Defects", unique_total)
                                kpi_speed.metric("Throughput", f"{proc_fps:.1f} frames/s")

                                if all_class_counts:
                                    chips = "".join(
                                        f"<span class='cr-class-chip'>{k}: <b>{v}</b></span>"
                                        for k, v in all_class_counts.most_common()
                                    )
                                    classes_slot.markdown(
                                        f"<div class='cr-class-row'>{chips}</div>",
                                        unsafe_allow_html=True,
                                    )

                                if len(timeline_rows) >= 2:
                                    tdf = pd.DataFrame(timeline_rows)
                                    chart_slot.line_chart(
                                        tdf.set_index("Frame")["Defects"],
                                        height=150,
                                    )

                                if total_video_frames > 0:
                                    pct = min(1.0, frame_idx / total_video_frames)
                                else:
                                    pct = min(0.99, (analyzed_count % 100) / 100.0)
                                progress_bar.progress(
                                    pct,
                                    text=(
                                        f"Analyzing frame {frame_idx}"
                                        + (f"/{total_video_frames}" if total_video_frames else "")
                                        + f" · {analyzed_count} analyzed · {elapsed:.1f}s elapsed"
                                    ),
                                )

                            out_path, out_ext = writer.close()
                            elapsed_total = time.perf_counter() - t_start
                            progress_bar.progress(
                                1.0,
                                text=(
                                    f"Complete — {analyzed_count} frame(s) analyzed "
                                    f"in {elapsed_total:.1f}s"
                                ),
                            )

                            out_video_bytes = None
                            if out_path and os.path.isfile(out_path):
                                with open(out_path, "rb") as vf:
                                    out_video_bytes = vf.read()

                            st.session_state["video_analysis_summary"] = {
                                "source_name": active_name,
                                "analyzed": analyzed_count,
                                "bad_frames": bad_frames,
                                "unique_total": unique_total,
                                "peak_defects": peak_defects,
                                "errors": total_errors,
                                "elapsed_sec": elapsed_total,
                                "class_counts": dict(all_class_counts),
                                "timeline": timeline_rows,
                                "video_bytes": out_video_bytes,
                                "video_ext": out_ext or ".webm",
                            }
                            if analyzed_count > 0:
                                st.success(
                                    f"Analysis complete! {analyzed_count} frame(s) analyzed in "
                                    f"{elapsed_total:.1f}s. Saved to **Analytics & Reports**."
                                )
                            elif total_errors == 0:
                                st.warning("No frames could be read from this video.")
                    finally:
                        cap.release()
                        if writer.writer is not None:
                            writer.close()
                        for p in (tmp_in, out_path):
                            if p and os.path.isfile(p):
                                try:
                                    os.unlink(p)
                                except OSError:
                                    pass

                # Persisted post-analysis report & replay player
                summary = st.session_state.get("video_analysis_summary")
                if summary and summary["analyzed"] > 0:
                    st.divider()
                    st.markdown(f"### Analysis Summary — `{summary['source_name']}`")
                    bad_pct = summary["bad_frames"] / summary["analyzed"] * 100.0
                    s1, s2, s3, s4, s5 = st.columns(5)
                    s1.metric("Frames Analyzed", summary["analyzed"])
                    s2.metric("Est. Unique Defects", summary["unique_total"])
                    s3.metric("Peak in Frame", summary["peak_defects"])
                    s4.metric("Bad Frame Rate", f"{bad_pct:.1f}%")
                    s5.metric("Total Time", f"{summary['elapsed_sec']:.1f}s")

                    if summary["class_counts"]:
                        render_class_chips(summary["class_counts"])

                    if summary["video_bytes"]:
                        st.markdown("#### Annotated Video Replay")
                        st.video(summary["video_bytes"])
                        safe_vname = sanitize_filename(
                            os.path.splitext(summary["source_name"])[0]
                        )
                        dl_ext = summary["video_ext"]
                        st.download_button(
                            f"Download Annotated Video ({dl_ext.lstrip('.').upper()})",
                            data=summary["video_bytes"],
                            file_name=f"clearoute_annotated_{safe_vname}{dl_ext}",
                            mime="video/webm" if dl_ext == ".webm" else "video/mp4",
                        )

                    if summary["timeline"]:
                        t_df = pd.DataFrame(summary["timeline"])
                        csv_bytes = t_df.to_csv(index=False).encode("utf-8")
                        safe_vname = sanitize_filename(
                            os.path.splitext(summary["source_name"])[0]
                        )
                        st.download_button(
                            "Download Frame-by-Frame CSV",
                            data=csv_bytes,
                            file_name=f"clearoute_{safe_vname}_frames.csv",
                            mime="text/csv",
                        )
        else:
            st.info(
                "Upload a road video on the left, or click **🎬 Load Built-in Demo Video** "
                "to test end-to-end detection immediately."
            )

    # -----------------------------------------------------------------------
    # MODE B: UPLOAD IMAGE
    # -----------------------------------------------------------------------
    elif source_type == "Upload Image":
        st.markdown("### Single Image Inspection")
        samples = get_sample_images()

        up_col, smp_col = st.columns([2.2, 1.3])
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload a road image (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="img_uploader",
            )
        selected_sample_bytes = None
        selected_sample_name = None
        with smp_col:
            if samples:
                st.markdown("**Quick Test Samples**")
                sample_labels = ["— Select a demo image —"] + [s[0] for s in samples]
                chosen = st.selectbox("Built-in sample images", sample_labels, label_visibility="collapsed")
                if chosen != sample_labels[0]:
                    idx = sample_labels.index(chosen) - 1
                    path = samples[idx][1]
                    if os.path.isfile(path):
                        with open(path, "rb") as sf:
                            selected_sample_bytes = sf.read()
                        selected_sample_name = os.path.basename(path)

        img_bytes = None
        img_name = None
        if uploaded_file is not None:
            img_bytes = uploaded_file.getvalue()
            img_name = uploaded_file.name
        elif selected_sample_bytes is not None:
            img_bytes = selected_sample_bytes
            img_name = selected_sample_name

        if img_bytes and img_name:
            cache_key = hashlib.md5(img_bytes + f"|{conf_threshold:.2f}|{use_local}".encode()).hexdigest()
            orig_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            if st.session_state.get("last_img_key") != cache_key:
                with st.spinner("Analyzing road surface..."):
                    try:
                        res = analyze_frame(
                            pil_to_jpeg_bytes(orig_pil, quality=92),
                            source_name=img_name,
                            conf=conf_threshold,
                            frame_index=1,
                            use_local=use_local,
                        )
                        st.session_state["last_img_key"] = cache_key
                        st.session_state["last_img_result"] = res
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
                        st.session_state.pop("last_img_result", None)

            cached_res = st.session_state.get("last_img_result")
            if cached_res:
                render_image_result(orig_pil, img_name, cached_res)
        else:
            st.info("Upload a road image or pick a built-in demo image on the right.")

    # -----------------------------------------------------------------------
    # MODE C: CAMERA SNAPSHOT
    # -----------------------------------------------------------------------
    else:
        st.markdown("### Webcam / Mobile Camera Inspection")
        snap = st.camera_input("Take a road photo to inspect immediately")
        if snap is not None:
            snap_bytes = snap.getvalue()
            snap_key = hashlib.md5(snap_bytes + f"|{conf_threshold:.2f}|{use_local}".encode()).hexdigest()
            orig_pil = Image.open(io.BytesIO(snap_bytes)).convert("RGB")
            if st.session_state.get("last_cam_key") != snap_key:
                with st.spinner("Analyzing camera snapshot..."):
                    try:
                        res = analyze_frame(
                            pil_to_jpeg_bytes(orig_pil, quality=90),
                            source_name="Camera Snapshot",
                            conf=conf_threshold,
                            frame_index=1,
                            use_local=use_local,
                        )
                        st.session_state["last_cam_key"] = snap_key
                        st.session_state["last_cam_result"] = res
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
                        st.session_state.pop("last_cam_result", None)
            if st.session_state.get("last_cam_result"):
                render_image_result(orig_pil, "camera_snapshot.jpg", st.session_state["last_cam_result"])


# ===========================================================================
# TAB 2: ANALYTICS & REPORTS
# ===========================================================================
with tab_reports:
    hdr_col, act_col = st.columns([3.5, 1.5])
    with hdr_col:
        st.markdown("### 📈 Audit History & Reports")
    with act_col:
        if st.button("🔄 Refresh Data", width="stretch"):
            st.rerun()

    history_data, hist_note = load_history_records(use_local)
    if hist_note:
        st.caption(hist_note)

    if not history_data:
        st.info(
            "No inspection records yet. Analyze an image or run the **Built-in Demo Video** "
            "in the **Live Surveillance** tab."
        )
    else:
        df = pd.DataFrame(history_data)
        if "id" in df.columns:
            df = df.sort_values("id", ascending=True).reset_index(drop=True)
        if "avg_conf" not in df.columns:
            df["avg_conf"] = 0.0
        if "detections" not in df.columns:
            df["detections"] = [[] for _ in range(len(df))]

        # Global KPIs
        total_sources = df["source"].nunique()
        total_frames = len(df)
        total_bad = int((df["potholes"] > 0).sum())
        global_unique = sum(
            calculate_unique_potholes(df[df["source"] == s]) for s in df["source"].unique()
        )

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Sources Inspected", total_sources)
        g2.metric("Total Frames Logged", total_frames)
        g3.metric("Bad Road Frames", f"{(total_bad / total_frames * 100):.1f}%")
        g4.metric("Total Est. Unique Defects", global_unique)

        st.divider()

        sources_list = list(df["source"].unique())
        sources_list.reverse()  # most recent first
        selected_src = st.selectbox(
            "Select Source to Inspect / Export",
            ["All Sources"] + sources_list,
        )

        if selected_src == "All Sources":
            sub = df.copy()
            report_title = "All Sources"
            unique_val = global_unique
        else:
            sub = df[df["source"] == selected_src].copy().reset_index(drop=True)
            report_title = selected_src
            unique_val = calculate_unique_potholes(sub)

        sub["seq"] = range(1, len(sub) + 1)
        bad_cnt = int((sub["potholes"] > 0).sum())
        good_cnt = len(sub) - bad_cnt
        peak_cnt = int(sub["potholes"].max()) if len(sub) else 0
        class_totals = aggregate_class_counts(sub)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Frames", len(sub))
        k2.metric("Est. Unique Defects", unique_val)
        k3.metric("Peak in Frame", peak_cnt)
        k4.metric("Clear vs Bad", f"{good_cnt} / {bad_cnt}")

        c_chart, c_side = st.columns([2.2, 1])
        with c_chart:
            st.markdown("#### Defect Detection Timeline")
            timeline_chart = (
                alt.Chart(sub)
                .mark_area(
                    line={"color": "#38bdf8", "strokeWidth": 2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(56,189,248,0.45)", offset=0),
                            alt.GradientStop(color="rgba(56,189,248,0.03)", offset=1),
                        ],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                    point=alt.OverlayMarkDef(color="#f87171", size=45),
                )
                .encode(
                    x=alt.X("seq:Q", title="Inspection Sequence #"),
                    y=alt.Y("potholes:Q", title="Defects Visible", scale=alt.Scale(domainMin=0)),
                    tooltip=["seq", "time", "source", "potholes", "status"],
                )
                .properties(height=280)
            )
            st.altair_chart(timeline_chart, width="stretch")

        with c_side:
            st.markdown("#### Road Condition Split")
            cond_df = pd.DataFrame(
                {"Condition": ["Clear Road", "Bad Road"], "Frames": [good_cnt, bad_cnt]}
            )
            cond_chart = (
                alt.Chart(cond_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Condition:N", title=""),
                    y=alt.Y("Frames:Q"),
                    color=alt.Color(
                        "Condition:N",
                        scale=alt.Scale(
                            domain=["Clear Road", "Bad Road"],
                            range=["#22c55e", "#ef4444"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Condition", "Frames"],
                )
                .properties(height=280)
            )
            st.altair_chart(cond_chart, width="stretch")

        if class_totals:
            st.markdown("#### Detections by Defect Class")
            cls_df = pd.DataFrame(
                [{"Class": k, "Count": v} for k, v in sorted(class_totals.items(), key=lambda x: -x[1])]
            )
            cls_chart = (
                alt.Chart(cls_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#0ea5e9")
                .encode(
                    x=alt.X("Count:Q"),
                    y=alt.Y("Class:N", sort="-x", title=""),
                    tooltip=["Class", "Count"],
                )
                .properties(height=max(110, 42 * len(cls_df)))
            )
            st.altair_chart(cls_chart, width="stretch")

        # Export & cleanup bar
        safe_name = sanitize_filename(report_title)
        exp1, exp2, exp3, exp4 = st.columns([1.2, 1.2, 1.2, 1.2])
        with exp1:
            pdf_bytes = generate_pdf(sub, report_title)
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"CleaRoute_Report_{safe_name}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
            )
        with exp2:
            export_cols = [c for c in ("seq", "time", "source", "potholes", "status", "avg_conf") if c in sub.columns]
            st.download_button(
                "📥 Download CSV",
                data=sub[export_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"CleaRoute_{safe_name}.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp3:
            if selected_src != "All Sources":
                if st.button("🗑️ Delete Selected Source", width="stretch"):
                    try:
                        clear_history_records(use_local, source=selected_src)
                        st.success(f"Deleted records for {selected_src}.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")
        with exp4:
            if st.button("🧹 Clear All History", width="stretch"):
                st.session_state["confirm_clear_all"] = True

        if st.session_state.get("confirm_clear_all"):
            st.warning("Are you sure you want to permanently delete **all** stored inspection records?")
            cy, cn = st.columns([1, 1])
            with cy:
                if st.button("Yes, delete everything", type="primary"):
                    try:
                        clear_history_records(use_local)
                        st.session_state.pop("confirm_clear_all", None)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Clear failed: {exc}")
            with cn:
                if st.button("Cancel"):
                    st.session_state.pop("confirm_clear_all", None)
                    st.rerun()

        st.divider()
        flt = st.radio(
            "Filter log rows",
            ["All", "Bad Road Only", "Clear Road Only"],
            horizontal=True,
        )
        view_df = sub.copy()
        if flt == "Bad Road Only":
            view_df = view_df[view_df["potholes"] > 0]
        elif flt == "Clear Road Only":
            view_df = view_df[view_df["potholes"] == 0]

        display_cols = [c for c in ("seq", "time", "source", "potholes", "status", "avg_conf") if c in view_df.columns]
        st.dataframe(
            view_df[display_cols].rename(
                columns={
                    "seq": "#",
                    "time": "Timestamp",
                    "source": "Source",
                    "potholes": "Defects",
                    "status": "Condition",
                    "avg_conf": "Avg Confidence",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 3: TEST GUIDE & SYSTEM
# ===========================================================================
with tab_guide:
    st.markdown("### How to Test CleaRoute Pro")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="cr-card">
              <h4>1. Test Video / CCTV Detection (1-Click Demo)</h4>
              <p>Open <b>Live Surveillance → Video / CCTV Surveillance</b>, click
              <b>Load Built-in Demo Video</b>, preview the road footage, and press
              <b>Start Video Analysis</b>. You'll see live bounding boxes, unique defect
              tracking, a replayable annotated WebM video, and downloadable CSV/video.</p>
            </div>
            <div class="cr-card">
              <h4>2. Test Single Image Detection</h4>
              <p>Switch to <b>Upload Image</b> and choose any built-in demo road image
              (clean road, potholes, or mixed manhole/drain/pothole) or upload your own JPG/PNG/WEBP.</p>
            </div>
            <div class="cr-card">
              <h4>3. Test Reports &amp; Exports</h4>
              <p>Open <b>Analytics &amp; Reports</b> to inspect the chronological timeline chart,
              road condition split, class breakdown, and download clean PDF audit reports or CSV files.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="cr-card">
              <h4>4. Architecture &amp; CLI Commands</h4>
              <p><b>Full Client–Server Mode (2 terminals):</b><br/>
              <code>uvicorn main:app --reload</code><br/>
              <code>streamlit run dashboard.py</code><br/><br/>
              <b>Standalone Mode (1 terminal):</b><br/>
              <code>streamlit run app.py</code><br/><br/>
              <b>Batch Folder Mode:</b><br/>
              <code>python detect.py --input input --output output --conf 0.25</code></p>
            </div>
            <div class="cr-card">
              <h4>5. FastAPI Endpoints</h4>
              <p>
              <code>GET /</code> · <code>GET /health</code> — status &amp; model info<br/>
              <code>POST /analyze</code> — multipart <code>file</code>, <code>source_name</code>, <code>conf</code>, <code>frame_index</code><br/>
              <code>GET /history?source=&amp;order=asc</code> — chronological history<br/>
              <code>GET /sources</code> — per-source summary<br/>
              <code>DELETE /clear_history?source=</code> — clear one or all sources
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Live Configuration")
    st.json(
        {
            "engine_active": "local_direct" if use_local else "fastapi_backend",
            "api_base": API_BASE,
            "backend_online": backend_online,
            "model_name": active_info.get("model_name"),
            "model_path": active_info.get("model_path"),
            "classes": active_info.get("classes"),
            "demo_video_path": demo_vid_path,
            "sample_images_count": len(get_sample_images()),
            "db_path": DB_PATH,
        }
    )
