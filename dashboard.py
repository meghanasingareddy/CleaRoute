"""CleaRoute Pro — Interactive AI Road Infrastructure Monitor.

Run with FastAPI backend (recommended):
    uvicorn main:app --reload          # terminal 1
    streamlit run dashboard.py         # terminal 2

Or run standalone — Auto engine seamlessly uses the local YOLO model.
Override backend URL with CLEAROUTE_API_URL.
"""
import base64
import hashlib
import io
import json
import os
import tempfile
import time
from collections import Counter

import altair as alt
import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

from core import (
    DB_PATH,
    BrowserVideoWriter,
    aggregate_class_counts,
    build_results_zip,
    calculate_unique_potholes,
    compute_road_health,
    delete_history,
    draw_annotations,
    fetch_history,
    generate_pdf,
    get_class_color_hex,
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
    page_title="CleaRoute Pro",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.environ.get("CLEAROUTE_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_URL = f"{API_BASE}/analyze"
HISTORY_URL = f"{API_BASE}/history"
CLEAR_URL = f"{API_BASE}/clear_history"
HEALTH_URL = f"{API_BASE}/health"

# --- CLEAN DESIGN SYSTEM CSS ---
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      }

      .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
      }

      /* Sleek compact header */
      .cr-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 1rem 1.35rem;
        margin-bottom: 1rem;
        border-radius: 16px;
        background: linear-gradient(125deg, #0b1220 0%, #131c31 60%, #0c2f4a 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        box-shadow: 0 8px 24px rgba(2, 6, 23, 0.25);
      }
      .cr-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
      }
      .cr-logo {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(14, 165, 233, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.35);
        font-size: 1.25rem;
      }
      .cr-title {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #f8fafc;
        line-height: 1.15;
      }
      .cr-subtitle {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 0.12rem;
      }
      .cr-top-right {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
      }
      .cr-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.68rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #e2e8f0;
      }
      .cr-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
      }

      /* Surface cards */
      .cr-card {
        background: rgba(17, 24, 39, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease, transform 0.2s ease;
      }
      .cr-card:hover {
        border-color: rgba(56, 189, 248, 0.35);
      }
      .cr-card-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
      }
      .cr-card-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
      }
      .cr-card-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 0.2rem;
      }

      /* Road Health Gauge Card */
      .cr-health {
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        background: rgba(17, 24, 39, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 0.75rem;
      }
      .cr-health-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.45rem;
      }
      .cr-health-score {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
      }
      .cr-health-track {
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.18);
        overflow: hidden;
      }
      .cr-health-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.35s ease;
      }

      /* Color-coded chips */
      .cr-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.42rem;
        margin: 0.35rem 0 0.6rem 0;
      }
      .cr-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #f1f5f9;
      }

      /* Status banners */
      .cr-banner {
        border-radius: 12px;
        padding: 0.65rem 0.95rem;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 0.4rem 0 0.75rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
      }

      /* Subtle helper panel */
      .cr-soft-box {
        background: rgba(14, 165, 233, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-bottom: 0.65rem;
      }

      /* Neat metric cards */
      div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
      }
      div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        color: #94a3b8;
      }
      div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 700;
      }

      /* Tighter image captions */
      div[data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
      }

      /* Cleaner sidebar dividers */
      section[data-testid="stSidebar"] hr {
        margin: 0.85rem 0;
        opacity: 0.25;
      }
      section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
      }

      /* Guide cards */
      .cr-guide-card {
        background: rgba(17, 24, 39, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        height: 100%;
        margin-bottom: 0.75rem;
      }
      .cr-guide-card h4 {
        margin: 0 0 0.4rem 0;
        font-size: 0.95rem;
        color: #f8fafc;
      }
      .cr-guide-card p {
        margin: 0;
        font-size: 0.84rem;
        line-height: 1.5;
        color: #cbd5e1;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- HELPERS ---
def decode_image(base64_string):
    return Image.open(io.BytesIO(base64.b64decode(base64_string))).convert("RGB")


def check_backend_health(timeout=1.5):
    try:
        r = requests.get(HEALTH_URL, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        r2 = requests.get(f"{API_BASE}/", timeout=timeout)
        if r2.status_code == 200:
            return r2.json()
    except Exception:
        return None
    return None


@st.cache_resource(show_spinner="Loading YOLO model...")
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
    return {
        "annotated_image": decode_image(data["image_base64"]),
        "annotated_rgb": None,
        "potholes_found": int(data.get("potholes_found", 0)),
        "road_quality": data.get("road_quality", "Good"),
        "detections": data.get("detections", []),
        "class_counts": data.get("class_counts", {}),
        "avg_confidence": float(data.get("avg_confidence", 0.0)),
        "inference_ms": float(data.get("inference_ms", 0.0)),
        "health_score": int(data.get("health_score", 100)),
        "grade": data.get("grade", "A"),
        "severity": data.get("severity", "Good"),
        "bbox_area_pct": float(data.get("bbox_area_pct", 0.0)),
        "image_width": int(data.get("image_width", 0)),
        "image_height": int(data.get("image_height", 0)),
        "timestamp": data.get("timestamp", ""),
        "record_id": data.get("record_id"),
    }


def analyze_frame(image_bytes, source_name, conf, frame_index, use_local, max_width=960, show_labels=True, show_conf=True):
    if use_local:
        model, _path = get_local_model()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        det = run_detection(
            model,
            pil_img,
            conf=conf,
            max_width=max_width,
            show_labels=show_labels,
            show_conf=show_conf,
        )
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
        r = requests.get(HISTORY_URL, params={"order": "asc"}, timeout=8)
        r.raise_for_status()
        return r.json(), None
    except Exception as exc:
        try:
            return fetch_history(order="asc", db_path=DB_PATH), f"Reading local DB (API offline: {exc})"
        except Exception:
            return [], str(exc)


def clear_history_records(use_local, source=None):
    if use_local:
        return delete_history(source=source, db_path=DB_PATH)
    params = {"source": source} if source else {}
    r = requests.delete(CLEAR_URL, params=params, timeout=8)
    r.raise_for_status()
    return r.json().get("deleted_rows", 0)


def probe_video_metadata(video_bytes, suffix=".mp4"):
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


def render_health_card(score, grade, severity, color, subtitle=""):
    st.markdown(
        f"""
        <div class="cr-health">
          <div class="cr-health-row">
            <div>
              <span style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;color:#94a3b8;font-weight:600;">Road Health Score</span>
              <div style="font-size:0.8rem;color:#cbd5e1;margin-top:0.1rem;">Grade <b>{grade}</b> · {severity}{' · ' + subtitle if subtitle else ''}</div>
            </div>
            <div class="cr-health-score" style="color:{color};">{score}<span style="font-size:0.95rem;color:#64748b;">/100</span></div>
          </div>
          <div class="cr-health-track">
            <div class="cr-health-fill" style="width:{max(2, min(100, score))}%;background:{color};"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_class_chips(class_counts):
    if not class_counts:
        return
    chips = "".join(
        f"<span class='cr-chip'><span class='cr-dot' style='background:{get_class_color_hex(cls)}'></span>{cls} <b>{cnt}</b></span>"
        for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1])
    )
    st.markdown(f"<div class='cr-chips'>{chips}</div>", unsafe_allow_html=True)


def render_interactive_image_inspector(
    orig_pil,
    img_name,
    raw_result,
    show_labels,
    show_conf,
    fill_alpha,
    key_prefix="img",
):
    """Interactive inspection view with instant client-side class/confidence filtering."""
    all_dets = raw_result.get("detections") or []
    present_classes = sorted({str(d.get("label", "defect")) for d in all_dets})

    # Clean interactive toolbar
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.8, 1.2])
    with ctrl1:
        view_mode = st.segmented_control(
            "View",
            ["Side by Side", "Annotated", "Original"],
            default="Side by Side",
            key=f"{key_prefix}_view_{img_name}",
            label_visibility="collapsed",
        ) or "Side by Side"
    with ctrl2:
        if present_classes:
            enabled_classes = st.pills(
                "Filter Classes",
                present_classes,
                default=present_classes,
                selection_mode="multi",
                key=f"{key_prefix}_cls_{img_name}",
                label_visibility="collapsed",
            )
            if enabled_classes is None:
                enabled_classes = present_classes
        else:
            enabled_classes = []
            st.caption("No defect classes detected at current threshold.")
    with ctrl3:
        display_min_conf = st.slider(
            "Min Display Conf",
            min_value=0.05,
            max_value=0.95,
            value=0.05,
            step=0.05,
            key=f"{key_prefix}_dconf_{img_name}",
            help="Filter visible boxes instantaneously without re-running the model.",
            label_visibility="collapsed",
        )

    # Match work image size so bboxes align perfectly
    work_img = orig_pil.convert("RGB")
    rw = raw_result.get("image_width") or work_img.width
    rh = raw_result.get("image_height") or work_img.height
    if (work_img.width, work_img.height) != (rw, rh) and rw > 0 and rh > 0:
        work_img = work_img.resize((rw, rh), Image.Resampling.LANCZOS)

    # Instant redraw with color-coded boxes & active filters
    annotated_pil, _annotated_rgb, filtered = draw_annotations(
        work_img,
        all_dets,
        enabled_classes=enabled_classes if present_classes else [],
        min_conf=display_min_conf,
        show_labels=show_labels,
        show_conf=show_conf,
        fill_alpha=fill_alpha,
    )
    health = compute_road_health(filtered, work_img.width, work_img.height)
    filtered_counts = dict(Counter(d["label"] for d in filtered))
    avg_conf = (
        round(sum(d["confidence"] for d in filtered) / len(filtered), 3)
        if filtered
        else 0.0
    )

    # Health Score + compact KPI strip
    h_col, m_col = st.columns([1.45, 2.55])
    with h_col:
        render_health_card(
            health["health_score"],
            health["grade"],
            health["severity"],
            health["color"],
            subtitle=f"{health['bbox_area_pct']:.1f}% area affected" if filtered else "Clean surface",
        )
    with m_col:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Defects", len(filtered))
        k2.metric("Condition", "Bad" if filtered else "Clear")
        k3.metric("Avg Conf", f"{avg_conf * 100:.0f}%" if filtered else "—")
        k4.metric("Latency", f"{raw_result['inference_ms']:.0f} ms")

    if filtered:
        render_class_chips(filtered_counts)

    # Image canvas
    if view_mode == "Side by Side":
        c1, c2 = st.columns(2)
        with c1:
            st.image(work_img, caption=f"Original · {img_name}", width="stretch")
        with c2:
            st.image(
                annotated_pil,
                caption=f"Annotated · {len(filtered)} defect(s) shown",
                width="stretch",
            )
    elif view_mode == "Annotated":
        st.image(
            annotated_pil,
            caption=f"Annotated · {img_name} ({len(filtered)} shown)",
            width="stretch",
        )
    else:
        st.image(work_img, caption=f"Original · {img_name}", width="stretch")

    # Details & Exports row
    exp_left, exp_mid, exp_right = st.columns([1.4, 1.4, 1.2])
    safe_base = sanitize_filename(os.path.splitext(img_name)[0])
    with exp_left:
        st.download_button(
            "Download Annotated PNG",
            data=pil_to_png_bytes(annotated_pil),
            file_name=f"clearoute_{safe_base}.png",
            mime="image/png",
            width="stretch",
        )
    with exp_mid:
        json_payload = json.dumps(
            {
                "image": img_name,
                "defects_count": len(filtered),
                "health_score": health["health_score"],
                "grade": health["grade"],
                "severity": health["severity"],
                "detections": filtered,
            },
            indent=2,
        ).encode("utf-8")
        st.download_button(
            "Download JSON Report",
            data=json_payload,
            file_name=f"clearoute_{safe_base}.json",
            mime="application/json",
            width="stretch",
        )
    with exp_right:
        if filtered:
            st.caption(f"Filter: conf ≥ `{display_min_conf:.2f}`")

    if filtered:
        with st.expander(f"Detection Breakdown ({len(filtered)} item(s))", expanded=False):
            det_df = pd.DataFrame(
                [
                    {
                        "Class": d["label"],
                        "Confidence": float(d["confidence"]),
                        "x1, y1, x2, y2": ", ".join(f"{v:.0f}" for v in d.get("bbox", [])),
                    }
                    for d in filtered
                ]
            )
            st.dataframe(
                det_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )


def altair_theme_config(chart):
    return (
        chart.configure(background="transparent")
        .configure_axis(
            labelColor="#94a3b8",
            titleColor="#cbd5e1",
            gridColor="rgba(148,163,184,0.12)",
            domainColor="rgba(148,163,184,0.22)",
        )
        .configure_view(strokeWidth=0)
        .configure_legend(labelColor="#cbd5e1", titleColor="#94a3b8")
    )


# --- CHECK BACKEND ---
backend_health = check_backend_health()
backend_online = backend_health is not None and backend_health.get("model_loaded", True)

# --- SIDEBAR (clean, calm, collapsible) ---
with st.sidebar:
    st.markdown("### Settings")

    with st.expander("Inference Engine", expanded=False):
        engine_choice = st.radio(
            "Mode",
            ["Auto (Recommended)", "FastAPI Backend", "Local Direct"],
            index=0,
            label_visibility="collapsed",
        )
        st.caption(f"API: `{API_BASE}`")

    if engine_choice == "FastAPI Backend":
        use_local = False
    elif engine_choice == "Local Direct":
        use_local = True
    else:
        use_local = not backend_online

    if use_local:
        try:
            _m, _p = get_local_model()
            active_info = get_model_info(_m, _p)
            active_status_label = "Local Engine"
            active_status_ok = True
        except Exception as exc:
            active_info = {
                "model_name": "Missing",
                "classes": {},
                "is_custom_model": False,
                "model_path": str(exc),
            }
            active_status_label = "Model Error"
            active_status_ok = False
    else:
        if backend_health:
            active_info = {
                "model_name": backend_health.get("model_name") or "best.pt",
                "model_path": backend_health.get("model_path", ""),
                "classes": backend_health.get("classes", {}),
                "is_custom_model": backend_health.get("is_custom_model", True),
            }
            active_status_label = "API Online" if backend_online else "Model Missing"
            active_status_ok = backend_online
        else:
            active_info = {"model_name": "Offline", "model_path": API_BASE, "classes": {}, "is_custom_model": False}
            active_status_label = "API Offline"
            active_status_ok = False

    dot_color = "#22c55e" if active_status_ok else "#ef4444"
    st.markdown(
        f"""
        <div class="cr-card" style="padding:0.7rem 0.85rem;">
          <div style="display:flex;align-items:center;gap:0.45rem;font-weight:700;font-size:0.86rem;color:#f8fafc;">
            <span class="cr-dot" style="background:{dot_color};"></span> {active_status_label}
          </div>
          <div style="font-size:0.76rem;color:#94a3b8;margin-top:0.18rem;">Model: <code>{active_info['model_name']}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    conf_threshold = st.slider(
        "Detection Confidence",
        min_value=0.05,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Model threshold used when analyzing new images or video frames.",
    )

    with st.expander("Annotation Style", expanded=False):
        show_labels = st.toggle("Show class labels", value=True)
        show_conf = st.toggle("Show confidence %", value=True)
        fill_alpha = st.slider("Box fill tint", 0.0, 0.35, 0.14, 0.02)

    with st.expander("Video Options", expanded=False):
        frame_stride = st.slider("Frame skip (stride)", 1, 15, 5, 1)
        max_video_width = st.select_slider(
            "Analysis width (px)", options=[640, 800, 960, 1280], value=960
        )
        max_frames_cap = st.number_input(
            "Max frames (0 = all)", min_value=0, max_value=2000, value=0, step=25
        )

    st.divider()
    if st.button("Refresh Status", width="stretch"):
        st.rerun()

    st.caption(
        "Tip: Use **Video Surveillance → Load Demo Video** or **Inspect → Demo Samples** "
        "to test every feature immediately."
    )

# --- COMPACT TOP BAR ---
demo_vid_path = get_demo_video_path()
demo_preview_path = get_demo_preview_video_path()

st.markdown(
    f"""
    <div class="cr-topbar">
      <div class="cr-brand">
        <div class="cr-logo">🚧</div>
        <div>
          <div class="cr-title">CleaRoute Pro</div>
          <div class="cr-subtitle">Interactive AI Road Defect Intelligence</div>
        </div>
      </div>
      <div class="cr-top-right">
        <span class="cr-badge"><span class="cr-dot" style="background:#ef4444;"></span>Pothole</span>
        <span class="cr-badge"><span class="cr-dot" style="background:#f59e0b;"></span>Drain Hole</span>
        <span class="cr-badge"><span class="cr-dot" style="background:#0ea5e9;"></span>Sewer Cover</span>
        <span class="cr-badge"><span class="cr-dot" style="background:{dot_color};"></span>{active_status_label} · {active_info['model_name']}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- CLEAN SEGMENTED NAVIGATION ---
page = st.segmented_control(
    "Navigation",
    ["Video Surveillance", "Inspect Images", "Camera", "Analytics & Reports", "Guide"],
    default="Video Surveillance",
    label_visibility="collapsed",
) or "Video Surveillance"

if engine_choice == "FastAPI Backend" and not backend_online:
    st.warning(
        f"FastAPI backend at `{API_BASE}` is offline. Start it with "
        "`uvicorn main:app --reload` or switch **Inference Engine** to **Auto (Recommended)**."
    )

st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 1: VIDEO SURVEILLANCE
# ===========================================================================
if page == "Video Surveillance":
    c_up, c_demo = st.columns([2.2, 1.1])
    with c_up:
        video_file = st.file_uploader(
            "Upload road video (MP4, AVI, MOV, MKV, WEBM)",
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

    with c_demo:
        st.markdown(
            "<div class='cr-soft-box'><b>Testing?</b> One-click load the built-in road survey demo video.</div>",
            unsafe_allow_html=True,
        )
        if demo_vid_path and st.button("🎬 Load Demo Video", width="stretch", type="secondary"):
            with open(demo_vid_path, "rb") as f:
                demo_bytes = f.read()
            st.session_state["active_video_bytes"] = demo_bytes
            st.session_state["active_video_name"] = os.path.basename(demo_vid_path)
            st.session_state["active_video_hash"] = hashlib.md5(demo_bytes).hexdigest()
            st.session_state["active_video_is_demo"] = True
            st.session_state.pop("video_analysis_summary", None)
            st.rerun()

    active_bytes = st.session_state.get("active_video_bytes")
    active_name = st.session_state.get("active_video_name")

    if active_bytes and active_name:
        suffix = os.path.splitext(active_name)[1] or ".mp4"
        meta = probe_video_metadata(active_bytes, suffix=suffix)

        if meta is None:
            st.error(f"Could not decode `{active_name}`. Please upload a valid MP4 or WebM video.")
        else:
            est = (
                max(1, meta["total_frames"] // frame_stride + (1 if meta["total_frames"] % frame_stride else 0))
                if meta["total_frames"] > 0
                else 0
            )
            if max_frames_cap > 0 and est > max_frames_cap:
                est = max_frames_cap

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Source", active_name[:16] + ("…" if len(active_name) > 16 else ""))
            m2.metric("Resolution", f"{meta['width']}×{meta['height']}")
            m3.metric("FPS", f"{meta['fps']:.0f}" if meta["fps"] else "—")
            m4.metric("Duration", f"{meta['duration_sec']:.1f}s" if meta["duration_sec"] else "—")
            m5.metric("Sample Frames", f"~{est}" if est else "Auto")

            with st.expander("Preview Source Video", expanded=not bool(st.session_state.get("video_analysis_summary"))):
                if st.session_state.get("active_video_is_demo") and demo_preview_path:
                    with open(demo_preview_path, "rb") as pv:
                        st.video(pv.read())
                else:
                    st.video(active_bytes)

            btn_run, btn_clr = st.columns([2.5, 1])
            with btn_run:
                start_clicked = st.button(
                    "▶ Start Video Analysis",
                    type="primary",
                    width="stretch",
                    disabled=not active_status_ok,
                )
            with btn_clr:
                if st.button("Clear Video", width="stretch"):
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

                progress_bar = st.progress(0.0, text="Preparing video stream...")
                live_left, live_right = st.columns([2.2, 1])
                with live_left:
                    frame_slot = st.empty()
                    chart_slot = st.empty()
                with live_right:
                    status_slot = st.empty()
                    health_slot = st.empty()
                    kpi_curr = st.empty()
                    kpi_unique = st.empty()
                    kpi_speed = st.empty()
                    chips_slot = st.empty()
                    err_slot = st.empty()

                total_v = meta["total_frames"]
                frame_idx = 0
                analyzed = 0
                prev_cnt = 0
                unique_total = 0
                bad_frames = 0
                peak_defects = 0
                health_scores = []
                consec_err = 0
                total_err = 0
                class_totals = Counter()
                timeline = []
                hotspots = []  # keep top 6 defect frames
                t0 = time.perf_counter()

                try:
                    if not cap.isOpened():
                        st.error("OpenCV could not open this video file.")
                    else:
                        while cap.isOpened():
                            ret, frame_bgr = cap.read()
                            if not ret:
                                break
                            frame_idx += 1
                            if frame_idx != 1 and (frame_idx % frame_stride != 0):
                                continue
                            if max_frames_cap > 0 and analyzed >= max_frames_cap:
                                break

                            pil_frame = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                            if pil_frame.width > max_video_width:
                                r = max_video_width / float(pil_frame.width)
                                pil_frame = pil_frame.resize(
                                    (int(max_video_width), max(1, int(pil_frame.height * r))),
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
                                    max_width=max_video_width,
                                    show_labels=show_labels,
                                    show_conf=show_conf,
                                )
                                consec_err = 0
                            except Exception as exc:
                                consec_err += 1
                                total_err += 1
                                err_slot.error(f"Frame #{frame_idx}: {exc}")
                                if consec_err >= 3:
                                    st.error(f"Stopped after 3 consecutive errors. Last error: `{exc}`")
                                    break
                                continue

                            # Consistent color-coded overlay for live feed + output video
                            ann_pil, ann_rgb, _ = draw_annotations(
                                pil_frame,
                                res["detections"],
                                show_labels=show_labels,
                                show_conf=show_conf,
                                fill_alpha=fill_alpha,
                            )
                            writer.write_rgb(ann_rgb)

                            analyzed += 1
                            curr = res["potholes_found"]
                            h_info = compute_road_health(res["detections"], pil_frame.width, pil_frame.height)
                            health_scores.append(h_info["health_score"])

                            if curr > 0:
                                bad_frames += 1
                            if curr > peak_defects:
                                peak_defects = curr
                            if curr > prev_cnt:
                                unique_total += curr - prev_cnt
                            prev_cnt = curr

                            for ck, cv_val in res["class_counts"].items():
                                class_totals[ck] += cv_val

                            # Save defect hotspot candidate
                            if curr > 0:
                                hotspots.append(
                                    {
                                        "frame": frame_idx,
                                        "defects": curr,
                                        "health_score": h_info["health_score"],
                                        "grade": h_info["grade"],
                                        "severity": h_info["severity"],
                                        "class_counts": dict(res["class_counts"]),
                                        "image_bytes": pil_to_jpeg_bytes(ann_pil, quality=86),
                                        "timestamp_sec": (frame_idx / meta["fps"]) if meta["fps"] else 0.0,
                                    }
                                )
                                hotspots.sort(key=lambda x: (-x["defects"], x["health_score"], x["frame"]))
                                hotspots = hotspots[:6]

                            elapsed = max(0.001, time.perf_counter() - t0)
                            timeline.append(
                                {
                                    "Frame": frame_idx,
                                    "Defects": curr,
                                    "Health": h_info["health_score"],
                                    "Status": "Bad" if curr > 0 else "Clear",
                                    "Classes": ", ".join(f"{k}:{v}" for k, v in res["class_counts"].items()) or "—",
                                }
                            )

                            frame_slot.image(
                                ann_pil,
                                caption=f"Frame #{frame_idx} · {curr} defect(s) · {res['inference_ms']:.0f} ms",
                                width="stretch",
                            )
                            if curr > 0:
                                status_slot.markdown(
                                    f"<div class='cr-banner' style='background:rgba(239,68,68,0.16);border:1px solid rgba(248,113,113,0.4);color:#fca5a5;'><span>Bad Road</span><span>{curr} defect(s)</span></div>",
                                    unsafe_allow_html=True,
                                )
                            else:
                                status_slot.markdown(
                                    "<div class='cr-banner' style='background:rgba(34,197,94,0.16);border:1px solid rgba(74,222,128,0.4);color:#86efac;'><span>Clear Road</span><span>OK</span></div>",
                                    unsafe_allow_html=True,
                                )
                            health_slot.progress(
                                h_info["health_score"] / 100.0,
                                text=f"Health: {h_info['health_score']}/100 ({h_info['grade']})",
                            )
                            kpi_curr.metric("In Frame", curr)
                            kpi_unique.metric("Est. Unique", unique_total)
                            kpi_speed.metric("Speed", f"{analyzed / elapsed:.1f} f/s")

                            if class_totals:
                                chips_slot.markdown(
                                    "<div class='cr-chips'>"
                                    + "".join(
                                        f"<span class='cr-chip'><span class='cr-dot' style='background:{get_class_color_hex(k)}'></span>{k} <b>{v}</b></span>"
                                        for k, v in class_totals.most_common()
                                    )
                                    + "</div>",
                                    unsafe_allow_html=True,
                                )

                            if len(timeline) >= 2:
                                chart_slot.line_chart(
                                    pd.DataFrame(timeline).set_index("Frame")["Defects"],
                                    height=130,
                                )

                            pct = min(1.0, frame_idx / total_v) if total_v > 0 else min(0.99, (analyzed % 100) / 100.0)
                            progress_bar.progress(
                                pct,
                                text=f"Frame {frame_idx}" + (f"/{total_v}" if total_v else "") + f" · {analyzed} analyzed · {elapsed:.1f}s",
                            )

                        out_path, out_ext = writer.close()
                        total_time = time.perf_counter() - t0
                        progress_bar.progress(1.0, text=f"Done — {analyzed} frame(s) in {total_time:.1f}s")

                        out_bytes = None
                        if out_path and os.path.isfile(out_path):
                            with open(out_path, "rb") as vf:
                                out_bytes = vf.read()

                        avg_h = int(round(sum(health_scores) / len(health_scores))) if health_scores else 100
                        st.session_state["video_analysis_summary"] = {
                            "source_name": active_name,
                            "analyzed": analyzed,
                            "bad_frames": bad_frames,
                            "unique_total": unique_total,
                            "peak_defects": peak_defects,
                            "avg_health": avg_h,
                            "elapsed_sec": total_time,
                            "class_counts": dict(class_totals),
                            "timeline": timeline,
                            "hotspots": sorted(hotspots, key=lambda x: x["frame"]),
                            "video_bytes": out_bytes,
                            "video_ext": out_ext or ".webm",
                        }
                        if analyzed > 0:
                            st.toast(f"Video analysis complete ({analyzed} frames).", icon="✅")
                            st.rerun()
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

            # --- CLEAN TABBED POST-ANALYSIS SUMMARY ---
            summary = st.session_state.get("video_analysis_summary")
            if summary and summary["analyzed"] > 0:
                st.divider()
                avg_h = summary["avg_health"]
                if avg_h >= 85:
                    g, sev, col = "A", "Good", "#22c55e"
                elif avg_h >= 65:
                    g, sev, col = "B", "Fair", "#eab308"
                elif avg_h >= 40:
                    g, sev, col = "C", "Poor", "#f97316"
                else:
                    g, sev, col = "D", "Critical", "#ef4444"

                hc, sc = st.columns([1.45, 2.55])
                with hc:
                    render_health_card(avg_h, g, sev, col, subtitle=f"{summary['analyzed']} frames")
                with sc:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Unique Defects", summary["unique_total"])
                    s2.metric("Peak in Frame", summary["peak_defects"])
                    s3.metric("Bad Frames", f"{summary['bad_frames'] / summary['analyzed'] * 100:.0f}%")
                    s4.metric("Duration", f"{summary['elapsed_sec']:.1f}s")

                if summary["class_counts"]:
                    render_class_chips(summary["class_counts"])

                r_tab1, r_tab2, r_tab3 = st.tabs(
                    [
                        "Annotated Replay",
                        f"Defect Hotspots ({len(summary['hotspots'])})",
                        "Timeline & CSV",
                    ]
                )

                safe_vn = sanitize_filename(os.path.splitext(summary["source_name"])[0])

                with r_tab1:
                    if summary["video_bytes"]:
                        st.video(summary["video_bytes"])
                        dl_ext = summary["video_ext"]
                        st.download_button(
                            f"Download Annotated Video ({dl_ext.lstrip('.').upper()})",
                            data=summary["video_bytes"],
                            file_name=f"clearoute_{safe_vn}{dl_ext}",
                            mime="video/webm" if dl_ext == ".webm" else "video/mp4",
                            type="primary",
                        )
                    else:
                        st.info("No annotated video stream was generated.")

                with r_tab2:
                    if summary["hotspots"]:
                        h_cols = st.columns(3)
                        for i, hs in enumerate(summary["hotspots"]):
                            with h_cols[i % 3]:
                                st.image(
                                    hs["image_bytes"],
                                    caption=f"Frame #{hs['frame']} ({hs['timestamp_sec']:.1f}s) · {hs['defects']} defect(s) · Health {hs['health_score']}",
                                    width="stretch",
                                )
                    else:
                        st.success("Zero defect hotspots found — the entire video looked clear!")

                with r_tab3:
                    t_df = pd.DataFrame(summary["timeline"])
                    if not t_df.empty:
                        chart = (
                            alt.Chart(t_df)
                            .mark_area(
                                line={"color": "#38bdf8", "strokeWidth": 2},
                                color=alt.Gradient(
                                    gradient="linear",
                                    stops=[
                                        alt.GradientStop(color="rgba(56,189,248,0.4)", offset=0),
                                        alt.GradientStop(color="rgba(56,189,248,0.02)", offset=1),
                                    ],
                                    x1=1, x2=1, y1=1, y2=0,
                                ),
                                point=alt.OverlayMarkDef(color="#ef4444", size=48),
                            )
                            .encode(
                                x=alt.X("Frame:Q", title="Video Frame #"),
                                y=alt.Y("Defects:Q", title="Defects Visible", scale=alt.Scale(domainMin=0)),
                                tooltip=["Frame", "Defects", "Health", "Status", "Classes"],
                            )
                            .properties(height=250)
                        )
                        st.altair_chart(altair_theme_config(chart), width="stretch")
                        st.dataframe(t_df, width="stretch", hide_index=True)
                        st.download_button(
                            "Download Frame CSV",
                            data=t_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"clearoute_{safe_vn}_frames.csv",
                            mime="text/csv",
                        )
    else:
        st.markdown(
            """
            <div class="cr-card" style="text-align:center;padding:2.2rem 1.2rem;">
              <div style="font-size:2rem;margin-bottom:0.4rem;">🎥</div>
              <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;">Ready to Analyze Road Video</div>
              <div style="font-size:0.86rem;color:#94a3b8;margin-top:0.25rem;">
                Upload a dashcam/CCTV video above or click <b>Load Demo Video</b> to run a full inspection with live bounding boxes, Road Health Score, defect hotspots, and replayable WebM output.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# PAGE 2: INSPECT IMAGES (Single & Batch Multi-Image)
# ===========================================================================
elif page == "Inspect Images":
    samples = get_sample_images()
    up_col, smp_col = st.columns([2.2, 1.3])
    with up_col:
        uploaded_files = st.file_uploader(
            "Upload one or multiple road images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="multi_img_uploader",
        )
    with smp_col:
        if samples:
            st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#cbd5e1;margin-bottom:0.35rem;'>Demo Samples</div>", unsafe_allow_html=True)
            pick = st.pills(
                "Quick demo images",
                [s[0].replace("Demo: ", "").replace("Sample: ", "") for s in samples],
                selection_mode="single",
                key="demo_sample_pill",
                label_visibility="collapsed",
            )
            if pick:
                match_idx = [s[0].replace("Demo: ", "").replace("Sample: ", "") for s in samples].index(pick)
                spath = samples[match_idx][1]
                st.session_state["active_sample_path"] = spath
            else:
                st.session_state.pop("active_sample_path", None)

    images_to_run = []
    if uploaded_files:
        for uf in uploaded_files:
            images_to_run.append((uf.name, uf.getvalue()))
    elif st.session_state.get("active_sample_path"):
        sp = st.session_state["active_sample_path"]
        if os.path.isfile(sp):
            with open(sp, "rb") as sf:
                images_to_run.append((os.path.basename(sp), sf.read()))

    if images_to_run:
        cache_store = st.session_state.setdefault("img_result_cache", {})
        batch_results = []

        with st.spinner(f"Analyzing {len(images_to_run)} image(s)..."):
            for name, raw_b in images_to_run:
                ck = hashlib.md5(raw_b + f"|{conf_threshold:.2f}|{use_local}".encode()).hexdigest()
                if ck not in cache_store:
                    orig_pil = Image.open(io.BytesIO(raw_b)).convert("RGB")
                    try:
                        res = analyze_frame(
                            pil_to_jpeg_bytes(orig_pil, quality=92),
                            source_name=name,
                            conf=conf_threshold,
                            frame_index=1,
                            use_local=use_local,
                            max_width=1280,
                            show_labels=show_labels,
                            show_conf=show_conf,
                        )
                        cache_store[ck] = {"orig": orig_pil, "res": res, "error": None}
                    except Exception as exc:
                        cache_store[ck] = {"orig": orig_pil, "res": None, "error": str(exc)}
                entry = cache_store[ck]
                batch_results.append((name, entry))

        # Single image → focused interactive inspector
        if len(batch_results) == 1:
            name, entry = batch_results[0]
            if entry["error"]:
                st.error(f"Analysis failed for `{name}`: {entry['error']}")
            else:
                render_interactive_image_inspector(
                    entry["orig"],
                    name,
                    entry["res"],
                    show_labels=show_labels,
                    show_conf=show_conf,
                    fill_alpha=fill_alpha,
                    key_prefix="single",
                )
        else:
            # Multi-image batch dashboard
            ok_items = [(n, e) for n, e in batch_results if not e["error"] and e["res"]]
            total_def = sum(e["res"]["potholes_found"] for _, e in ok_items)
            avg_h = int(round(sum(e["res"]["health_score"] for _, e in ok_items) / len(ok_items))) if ok_items else 100
            bad_imgs = sum(1 for _, e in ok_items if e["res"]["potholes_found"] > 0)

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Images Analyzed", len(ok_items))
            b2.metric("Total Defects", total_def)
            b3.metric("Avg Road Health", f"{avg_h}/100")
            b4.metric("Images With Defects", f"{bad_imgs} / {len(ok_items)}")

            rows = [
                {
                    "Image": n,
                    "Defects": e["res"]["potholes_found"],
                    "Health": e["res"]["health_score"],
                    "Grade": e["res"]["grade"],
                    "Condition": e["res"]["road_quality"],
                    "Avg Conf": e["res"]["avg_confidence"],
                    "Classes": ", ".join(f"{k}:{v}" for k, v in e["res"]["class_counts"].items()) or "—",
                }
                for n, e in ok_items
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Health": st.column_config.ProgressColumn(
                        "Health", min_value=0, max_value=100, format="%d/100"
                    ),
                    "Avg Conf": st.column_config.ProgressColumn(
                        "Avg Conf", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
            )

            # Zip export
            zip_payload = []
            for n, e in ok_items:
                ann_p, _, _ = draw_annotations(
                    e["orig"],
                    e["res"]["detections"],
                    show_labels=show_labels,
                    show_conf=show_conf,
                    fill_alpha=fill_alpha,
                )
                zip_payload.append({"name": n, "annotated_image": ann_p, **e["res"]})
            st.download_button(
                "Download All Annotated Images + CSV (ZIP)",
                data=build_results_zip(zip_payload),
                file_name="clearoute_batch_results.zip",
                mime="application/zip",
                type="primary",
            )

            st.divider()
            inspect_name = st.selectbox("Inspect image interactively", [n for n, _ in ok_items])
            chosen_entry = dict(ok_items)[inspect_name]
            render_interactive_image_inspector(
                chosen_entry["orig"],
                inspect_name,
                chosen_entry["res"],
                show_labels=show_labels,
                show_conf=show_conf,
                fill_alpha=fill_alpha,
                key_prefix="batch",
            )
    else:
        st.markdown(
            """
            <div class="cr-card" style="text-align:center;padding:2.2rem 1.2rem;">
              <div style="font-size:2rem;margin-bottom:0.4rem;">🖼️</div>
              <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;">Inspect Single or Batch Road Images</div>
              <div style="font-size:0.86rem;color:#94a3b8;margin-top:0.25rem;">
                Upload one or more road photos above, or tap a <b>Demo Sample</b> pill to test live class filtering, Road Health Score, and JSON/PNG/ZIP exports.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# PAGE 3: CAMERA SNAPSHOT
# ===========================================================================
elif page == "Camera":
    snap = st.camera_input("Capture a road surface snapshot")
    if snap is not None:
        raw_b = snap.getvalue()
        ck = hashlib.md5(raw_b + f"|{conf_threshold:.2f}|{use_local}".encode()).hexdigest()
        cache_store = st.session_state.setdefault("img_result_cache", {})
        if ck not in cache_store:
            orig_pil = Image.open(io.BytesIO(raw_b)).convert("RGB")
            with st.spinner("Analyzing camera snapshot..."):
                try:
                    res = analyze_frame(
                        pil_to_jpeg_bytes(orig_pil, quality=90),
                        source_name="Camera Snapshot",
                        conf=conf_threshold,
                        frame_index=1,
                        use_local=use_local,
                        max_width=1280,
                        show_labels=show_labels,
                        show_conf=show_conf,
                    )
                    cache_store[ck] = {"orig": orig_pil, "res": res, "error": None}
                except Exception as exc:
                    cache_store[ck] = {"orig": orig_pil, "res": None, "error": str(exc)}
        entry = cache_store[ck]
        if entry["error"]:
            st.error(f"Camera analysis failed: {entry['error']}")
        else:
            render_interactive_image_inspector(
                entry["orig"],
                "camera_snapshot.jpg",
                entry["res"],
                show_labels=show_labels,
                show_conf=show_conf,
                fill_alpha=fill_alpha,
                key_prefix="cam",
            )

# ===========================================================================
# PAGE 4: ANALYTICS & REPORTS
# ===========================================================================
elif page == "Analytics & Reports":
    history_data, hist_note = load_history_records(use_local)
    if hist_note:
        st.caption(hist_note)

    if not history_data:
        st.markdown(
            """
            <div class="cr-card" style="text-align:center;padding:2.2rem 1.2rem;">
              <div style="font-size:2rem;margin-bottom:0.4rem;">📊</div>
              <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;">No Inspection Data Yet</div>
              <div style="font-size:0.86rem;color:#94a3b8;margin-top:0.25rem;">
                Run the built-in demo video or inspect an image to populate charts, health scores, and downloadable PDF audit reports.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(history_data)
        if "id" in df.columns:
            df = df.sort_values("id", ascending=True).reset_index(drop=True)
        if "avg_conf" not in df.columns:
            df["avg_conf"] = 0.0
        if "detections" not in df.columns:
            df["detections"] = [[] for _ in range(len(df))]

        # Compute per-row Road Health Score
        df["health"] = [
            compute_road_health(d if isinstance(d, list) else [])["health_score"]
            for d in df["detections"]
        ]

        # Global KPI row
        total_sources = int(df["source"].nunique())
        total_frames = len(df)
        total_bad = int((df["potholes"] > 0).sum())
        avg_global_health = int(round(df["health"].mean()))
        global_unique = sum(
            calculate_unique_potholes(df[df["source"] == s]) for s in df["source"].unique()
        )

        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Sources", total_sources)
        g2.metric("Logged Frames", total_frames)
        g3.metric("Avg Health", f"{avg_global_health}/100")
        g4.metric("Bad Frame Rate", f"{total_bad / total_frames * 100:.0f}%")
        g5.metric("Unique Defects", global_unique)

        # Clean interactive filter bar
        f1, f2, f3 = st.columns([2, 1.3, 1])
        with f1:
            sources_list = list(df["source"].unique())
            sources_list.reverse()
            selected_src = st.selectbox("Source", ["All Sources"] + sources_list)
        with f2:
            cond_filter = st.segmented_control(
                "Condition",
                ["All", "Bad", "Clear"],
                default="All",
                label_visibility="collapsed",
            ) or "All"
        with f3:
            search_q = st.text_input(
                "Search", placeholder="Filter source...", label_visibility="collapsed"
            )

        sub = df.copy()
        if selected_src != "All Sources":
            sub = sub[sub["source"] == selected_src].copy()
        if search_q:
            sub = sub[sub["source"].str.contains(search_q, case=False, na=False)]
        if cond_filter == "Bad":
            sub = sub[sub["potholes"] > 0]
        elif cond_filter == "Clear":
            sub = sub[sub["potholes"] == 0]

        sub = sub.reset_index(drop=True)
        sub["seq"] = range(1, len(sub) + 1)
        report_title = selected_src

        if sub.empty:
            st.info("No records match the active filter.")
        else:
            bad_cnt = int((sub["potholes"] > 0).sum())
            good_cnt = len(sub) - bad_cnt
            cls_totals = aggregate_class_counts(sub)

            c_left, c_right = st.columns([2.2, 1])
            with c_left:
                st.markdown("#### Defects & Road Health Timeline")
                tl_chart = (
                    alt.Chart(sub)
                    .mark_area(
                        line={"color": "#38bdf8", "strokeWidth": 2},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(56,189,248,0.42)", offset=0),
                                alt.GradientStop(color="rgba(56,189,248,0.02)", offset=1),
                            ],
                            x1=1, x2=1, y1=1, y2=0,
                        ),
                        point=alt.OverlayMarkDef(color="#f87171", size=42),
                    )
                    .encode(
                        x=alt.X("seq:Q", title="Sequence #"),
                        y=alt.Y("potholes:Q", title="Defects", scale=alt.Scale(domainMin=0)),
                        tooltip=["seq", "time", "source", "potholes", "health", "status"],
                    )
                    .properties(height=255)
                )
                st.altair_chart(altair_theme_config(tl_chart), width="stretch")

            with c_right:
                st.markdown("#### Condition Mix")
                donut_df = pd.DataFrame(
                    {"Condition": ["Clear Road", "Bad Road"], "Frames": [good_cnt, bad_cnt]}
                )
                donut = (
                    alt.Chart(donut_df)
                    .mark_arc(innerRadius=58, outerRadius=96, cornerRadius=4)
                    .encode(
                        theta=alt.Theta("Frames:Q"),
                        color=alt.Color(
                            "Condition:N",
                            scale=alt.Scale(
                                domain=["Clear Road", "Bad Road"],
                                range=["#22c55e", "#ef4444"],
                            ),
                            legend=alt.Legend(orient="bottom"),
                        ),
                        tooltip=["Condition", "Frames"],
                    )
                    .properties(height=255)
                )
                st.altair_chart(altair_theme_config(donut), width="stretch")

            if cls_totals:
                st.markdown("#### Detections by Class")
                cls_df = pd.DataFrame(
                    [
                        {"Class": k, "Count": v, "Color": get_class_color_hex(k)}
                        for k, v in sorted(cls_totals.items(), key=lambda x: -x[1])
                    ]
                )
                cls_bar = (
                    alt.Chart(cls_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                    .encode(
                        x=alt.X("Count:Q", title="Total Detections"),
                        y=alt.Y("Class:N", sort="-x", title=""),
                        color=alt.Color("Color:N", scale=None, legend=None),
                        tooltip=["Class", "Count"],
                    )
                    .properties(height=max(100, 42 * len(cls_df)))
                )
                st.altair_chart(altair_theme_config(cls_bar), width="stretch")

            # Export & management bar
            safe_name = sanitize_filename(report_title)
            e1, e2, e3, e4 = st.columns([1.25, 1.05, 1.05, 1.15])
            with e1:
                st.download_button(
                    "📄 Download PDF Report",
                    data=generate_pdf(sub, report_title),
                    file_name=f"CleaRoute_Report_{safe_name}.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
            with e2:
                exp_cols = [c for c in ("seq", "time", "source", "potholes", "health", "status", "avg_conf") if c in sub.columns]
                st.download_button(
                    "📥 Export CSV",
                    data=sub[exp_cols].to_csv(index=False).encode("utf-8"),
                    file_name=f"CleaRoute_{safe_name}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with e3:
                if selected_src != "All Sources" and st.button("Delete Source", width="stretch"):
                    try:
                        clear_history_records(use_local, source=selected_src)
                        st.toast(f"Deleted {selected_src}", icon="🗑️")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")
                elif selected_src == "All Sources":
                    st.download_button(
                        "Export JSON",
                        data=sub[exp_cols].to_json(orient="records", indent=2).encode("utf-8"),
                        file_name=f"CleaRoute_{safe_name}.json",
                        mime="application/json",
                        width="stretch",
                    )
            with e4:
                with st.popover("🧹 Clear History", width="stretch"):
                    st.caption("Permanently remove all stored records?")
                    if st.button("Confirm Delete All", type="primary", width="stretch"):
                        try:
                            clear_history_records(use_local)
                            st.toast("All history cleared.", icon="🧹")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Clear failed: {exc}")

            # Clean source comparison table + log tabs
            t_log, t_cmp = st.tabs(["Inspection Log", "Source Comparison"])
            with t_log:
                disp_cols = [c for c in ("seq", "time", "source", "potholes", "health", "status", "avg_conf") if c in sub.columns]
                st.dataframe(
                    sub[disp_cols].rename(
                        columns={
                            "seq": "#",
                            "time": "Timestamp",
                            "source": "Source",
                            "potholes": "Defects",
                            "health": "Health",
                            "status": "Condition",
                            "avg_conf": "Avg Conf",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Health": st.column_config.ProgressColumn(
                            "Health", min_value=0, max_value=100, format="%d/100"
                        ),
                        "Avg Conf": st.column_config.ProgressColumn(
                            "Avg Conf", min_value=0.0, max_value=1.0, format="%.2f"
                        ),
                    },
                )
            with t_cmp:
                cmp_rows = []
                for s_name, grp in df.groupby("source"):
                    cmp_rows.append(
                        {
                            "Source": s_name,
                            "Frames": len(grp),
                            "Unique Defects": calculate_unique_potholes(grp),
                            "Peak": int(grp["potholes"].max()),
                            "Avg Health": int(round(grp["health"].mean())),
                            "Last Seen": str(grp["time"].max()),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(cmp_rows).sort_values("Avg Health"),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Avg Health": st.column_config.ProgressColumn(
                            "Avg Health", min_value=0, max_value=100, format="%d/100"
                        )
                    },
                )

# ===========================================================================
# PAGE 5: GUIDE & SYSTEM
# ===========================================================================
else:
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            <div class="cr-guide-card">
              <h4>1. Video Surveillance &amp; Demo</h4>
              <p>Open <b>Video Surveillance</b>, click <b>Load Demo Video</b>, and press
              <b>Start Video Analysis</b>. Watch color-coded bounding boxes live, inspect
              <b>Defect Hotspots</b>, replay the annotated WebM video, and export CSV.</p>
            </div>
            <div class="cr-guide-card">
              <h4>2. Interactive Image &amp; Batch Mode</h4>
              <p>Open <b>Inspect Images</b> to test single or multiple photos at once. Toggle
              class pills (<code>Pothole</code>, <code>Drain Hole</code>, <code>Sewer Cover</code>),
              adjust the display confidence slider instantaneously, and download PNG, JSON, or ZIP.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="cr-guide-card">
              <h4>3. Analytics &amp; Audit PDF</h4>
              <p>Open <b>Analytics &amp; Reports</b> to compare sources by Road Health Score,
              filter inspections by condition, explore interactive charts, and download clean
              PDF audit reports with Windows-safe filenames.</p>
            </div>
            <div class="cr-guide-card">
              <h4>4. Run Commands</h4>
              <p>
              <b>Full Stack:</b> <code>uvicorn main:app --reload</code> &nbsp;+&nbsp; <code>streamlit run dashboard.py</code><br/>
              <b>Standalone:</b> <code>streamlit run app.py</code><br/>
              <b>Batch CLI:</b> <code>python detect.py --input input --output output</code>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### System Status")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Engine", "Local Direct" if use_local else "FastAPI")
    s2.metric("Model", active_info.get("model_name", "—"))
    s3.metric("Classes", len(active_info.get("classes", {})))
    s4.metric("Demo Video", "Ready" if demo_vid_path else "Missing")
    st.caption(f"Model path: `{active_info.get('model_path', '—')}` · Database: `{DB_PATH}`")
