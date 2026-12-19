"""Standalone CleaRoute Streamlit app (no FastAPI backend required).

Run with:
    streamlit run app.py
"""
import hashlib
import os
import tempfile
import time
from collections import Counter

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from core import (
    BrowserVideoWriter,
    compute_road_health,
    draw_annotations,
    get_class_color_hex,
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

st.html(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.block-container,
[data-testid="stMainBlockContainer"] {
  padding-top: 3.75rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1320px !important;
}
.cr-health {
  border-radius: 14px; padding: 0.9rem 1.1rem;
  background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(148, 163, 184, 0.24);
}
.cr-health-track {
  width: 100%; height: 8px; border-radius: 999px;
  background: rgba(148, 163, 184, 0.22); overflow: hidden; margin-top: 0.45rem;
}
.cr-health-fill { height: 100%; border-radius: 999px; }
.cr-chip {
  display: inline-flex; align-items: center; gap: 0.35rem;
  padding: 0.24rem 0.62rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
  background: rgba(15, 23, 42, 0.88); border: 1px solid rgba(148, 163, 184, 0.26);
  color: #f8fafc !important; margin-right: 0.4rem; margin-bottom: 0.35rem;
}
.cr-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
div[data-testid="stMetric"] {
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 12px; padding: 0.7rem 0.9rem;
}
div[data-testid="stImage"] img {
  border-radius: 12px; border: 1px solid rgba(148, 163, 184, 0.2);
}
</style>"""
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

st.html(
    f"""<div style="display:flex;flex-direction:row;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.9rem;padding:1.2rem 1.55rem;margin-bottom:1.1rem;border-radius:16px;background:linear-gradient(125deg,#0f172a 0%,#1e293b 58%,#075985 100%);border:1px solid rgba(56,189,248,0.38);box-shadow:0 10px 28px rgba(2,6,23,0.28);font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
  <div style="display:flex;flex-direction:row;align-items:center;gap:0.9rem;">
    <div style="width:48px;height:48px;min-width:48px;border-radius:12px;display:flex;align-items:center;justify-content:center;background:rgba(14,165,233,0.22);border:1px solid rgba(56,189,248,0.48);font-size:1.55rem;line-height:1;">🚧</div>
    <div>
      <div style="font-size:1.6rem;font-weight:800;letter-spacing:-0.025em;color:#ffffff;line-height:1.15;margin:0;">CleaRoute Standalone</div>
      <div style="font-size:0.9rem;font-weight:500;color:#e2e8f0;margin-top:0.2rem;line-height:1.3;">Direct local YOLOv8 road defect detection · No backend needed</div>
    </div>
  </div>
  <div style="display:flex;flex-direction:row;align-items:center;flex-wrap:wrap;gap:0.45rem;">
    <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.32rem 0.72rem;border-radius:999px;font-size:0.78rem;font-weight:600;background:rgba(15,23,42,0.8);border:1px solid rgba(148,163,184,0.32);color:#f8fafc;"><span style="width:8px;height:8px;border-radius:50%;background:#ef4444;display:inline-block;"></span>Pothole</span>
    <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.32rem 0.72rem;border-radius:999px;font-size:0.78rem;font-weight:600;background:rgba(15,23,42,0.8);border:1px solid rgba(148,163,184,0.32);color:#f8fafc;"><span style="width:8px;height:8px;border-radius:50%;background:#f59e0b;display:inline-block;"></span>Drain Hole</span>
    <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.32rem 0.72rem;border-radius:999px;font-size:0.78rem;font-weight:600;background:rgba(15,23,42,0.8);border:1px solid rgba(148,163,184,0.32);color:#f8fafc;"><span style="width:8px;height:8px;border-radius:50%;background:#0ea5e9;display:inline-block;"></span>Sewer Cover</span>
    <span style="display:inline-flex;align-items:center;gap:0.38rem;padding:0.32rem 0.72rem;border-radius:999px;font-size:0.78rem;font-weight:600;background:rgba(15,23,42,0.8);border:1px solid rgba(148,163,184,0.32);color:#f8fafc;"><span style="width:8px;height:8px;border-radius:50%;background:#22c55e;display:inline-block;"></span>{model_info['model_name']}</span>
  </div>
</div>"""
)

with st.sidebar:
    st.markdown("### Settings")
    confidence = st.slider("Detection Confidence", 0.05, 0.90, 0.25, 0.05)
    with st.expander("Annotation Style", expanded=False):
        show_labels = st.toggle("Show class labels", value=True)
        show_conf = st.toggle("Show confidence %", value=True)
        fill_alpha = st.slider("Box fill tint", 0.0, 0.35, 0.14, 0.02)
    with st.expander("Video Options", expanded=False):
        frame_stride = st.slider("Frame skip (stride)", 1, 15, 5, 1)
    st.divider()
    st.caption(f"Model: `{model_path}`")
    if not model_info["is_custom_model"]:
        st.warning("Using COCO fallback model. Add `models/best.pt` for road defects.")

mode = st.segmented_control(
    "Mode",
    ["Inspect Image", "Video / Demo"],
    default="Inspect Image",
    label_visibility="collapsed",
) or "Inspect Image"

if mode == "Inspect Image":
    samples = get_sample_images()
    up_col, smp_col = st.columns([2.1, 1.3])
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload a road image", type=["jpg", "png", "jpeg", "webp"]
        )
    selected_path = None
    with smp_col:
        if samples:
            st.markdown("<div style='font-size:0.82rem;font-weight:600;color:#cbd5e1;margin-bottom:0.35rem;'>Demo Samples</div>", unsafe_allow_html=True)
            short_labels = [s[0].replace("Demo: ", "").replace("Sample: ", "") for s in samples]
            pick = st.pills(
                "Samples",
                short_labels,
                selection_mode="single",
                label_visibility="collapsed",
            )
            if pick:
                selected_path = samples[short_labels.index(pick)][1]

    img = None
    img_name = None
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        img_name = uploaded_file.name
    elif selected_path and os.path.isfile(selected_path):
        img = Image.open(selected_path).convert("RGB")
        img_name = os.path.basename(selected_path)

    if img is not None and img_name:
        ck = hashlib.md5(img.tobytes()[:4096] + f"{img.size}|{confidence:.2f}".encode()).hexdigest()
        cache = st.session_state.setdefault("standalone_cache", {})
        if ck not in cache:
            with st.spinner("Detecting road defects..."):
                cache[ck] = run_detection(model, img, conf=confidence, max_width=1280)
        det = cache[ck]

        all_dets = det["detections"]
        classes = sorted({d["label"] for d in all_dets})

        t1, t2, t3 = st.columns([1.4, 1.8, 1.2])
        with t1:
            view = st.segmented_control(
                "View",
                ["Side by Side", "Annotated", "Original"],
                default="Side by Side",
                label_visibility="collapsed",
            ) or "Side by Side"
        with t2:
            enabled = (
                st.pills("Classes", classes, default=classes, selection_mode="multi", label_visibility="collapsed")
                if classes
                else []
            )
            if enabled is None:
                enabled = classes
        with t3:
            min_disp = st.slider("Min Conf", 0.05, 0.95, 0.05, 0.05, label_visibility="collapsed")

        ann_pil, _rgb, filtered = draw_annotations(
            img,
            all_dets,
            enabled_classes=enabled if classes else [],
            min_conf=min_disp,
            show_labels=show_labels,
            show_conf=show_conf,
            fill_alpha=fill_alpha,
        )
        health = compute_road_health(filtered, img.width, img.height)
        counts = dict(Counter(d["label"] for d in filtered))

        hc, mc = st.columns([1.4, 2.6])
        with hc:
            st.markdown(
                f"""
                <div class="cr-health">
                  <div style="display:flex;justify-content:space-between;align-items:baseline;">
                    <span style="font-size:0.78rem;color:#94a3b8;font-weight:600;text-transform:uppercase;">Road Health · Grade {health['grade']}</span>
                    <span style="font-size:1.65rem;font-weight:800;color:{health['color']};">{health['health_score']}<span style="font-size:0.9rem;color:#64748b;">/100</span></span>
                  </div>
                  <div class="cr-health-track"><div class="cr-health-fill" style="width:{max(2, health['health_score'])}%;background:{health['color']};"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with mc:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Defects", len(filtered))
            k2.metric("Condition", "Bad" if filtered else "Clear")
            k3.metric("Avg Conf", f"{sum(d['confidence'] for d in filtered)/len(filtered)*100:.0f}%" if filtered else "—")
            k4.metric("Latency", f"{det['inference_ms']:.0f} ms")

        if counts:
            st.markdown(
                "".join(
                    f"<span class='cr-chip'><span class='cr-dot' style='background:{get_class_color_hex(k)}'></span>{k} <b>{v}</b></span>"
                    for k, v in counts.items()
                ),
                unsafe_allow_html=True,
            )

        if view == "Side by Side":
            c1, c2 = st.columns(2)
            c1.image(img, caption=f"Original · {img_name}", width="stretch")
            c2.image(ann_pil, caption=f"Annotated · {len(filtered)} shown", width="stretch")
        elif view == "Annotated":
            st.image(ann_pil, caption=f"Annotated · {img_name}", width="stretch")
        else:
            st.image(img, caption=f"Original · {img_name}", width="stretch")

        st.download_button(
            "Download Annotated PNG",
            data=pil_to_png_bytes(ann_pil),
            file_name=f"clearoute_{sanitize_filename(os.path.splitext(img_name)[0])}.png",
            mime="image/png",
        )
        if filtered:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Class": d["label"],
                            "Confidence": float(d["confidence"]),
                            "Box": ", ".join(f"{v:.0f}" for v in d["bbox"]),
                        }
                        for d in filtered
                    ]
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )
    else:
        st.info("Upload a road image or tap a **Demo Sample** pill above to begin.")

else:
    demo_path = get_demo_video_path()
    demo_preview = get_demo_preview_video_path()
    c_u, c_d = st.columns([2.1, 1.1])
    with c_u:
        uploaded_vid = st.file_uploader(
            "Upload road video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            key="standalone_vid_upload",
        )
    with c_d:
        if demo_path and st.button("🎬 Load Demo Video", width="stretch"):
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
        st.caption(f"Loaded: **{video_name}** ({len(video_bytes) / 1024:.0f} KB)")
        st.video(
            st.session_state.get("standalone_demo_preview", video_bytes)
            if "standalone_demo_bytes" in st.session_state
            else video_bytes
        )
        if st.button("▶ Start Video Analysis", type="primary"):
            suffix = os.path.splitext(video_name)[1] or ".mp4"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(video_bytes)
            cap = cv2.VideoCapture(tmp_path)
            writer = BrowserVideoWriter(fps=5.0)
            out_path = None
            try:
                if not cap.isOpened():
                    st.error("OpenCV could not open this video file.")
                else:
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                    prog = st.progress(0.0, text="Starting...")
                    cf, ck = st.columns([2.2, 1])
                    feed = cf.empty()
                    kpi_s = ck.empty()
                    kpi_c = ck.empty()
                    kpi_u = ck.empty()
                    idx, analyzed, prev_cnt, unique_tot = 0, 0, 0, 0
                    t0 = time.perf_counter()
                    while cap.isOpened():
                        ret, frm = cap.read()
                        if not ret:
                            break
                        idx += 1
                        if idx != 1 and idx % frame_stride != 0:
                            continue
                        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                        det = run_detection(
                            model,
                            Image.fromarray(rgb),
                            conf=confidence,
                            max_width=960,
                            show_labels=show_labels,
                            show_conf=show_conf,
                        )
                        writer.write_rgb(det["annotated_rgb"])
                        analyzed += 1
                        curr = det["potholes_found"]
                        if curr > prev_cnt:
                            unique_tot += curr - prev_cnt
                        prev_cnt = curr
                        feed.image(det["annotated_image"], caption=f"Frame #{idx} · Health {det['health_score']}/100", width="stretch")
                        if curr > 0:
                            kpi_s.error(f"Bad Road · {curr} defect(s)")
                        else:
                            kpi_s.success("Clear Road")
                        kpi_c.metric("Current Defects", curr)
                        kpi_u.metric("Est. Unique", unique_tot)
                        if total_frames > 0:
                            prog.progress(min(1.0, idx / total_frames), text=f"Frame {idx}/{total_frames} · {time.perf_counter() - t0:.1f}s")
                    out_path, out_ext = writer.close()
                    prog.progress(1.0, text=f"Complete — {analyzed} frame(s)")
                    if out_path and os.path.isfile(out_path):
                        with open(out_path, "rb") as vf:
                            out_b = vf.read()
                        st.video(out_b)
                        st.download_button(
                            f"Download Annotated Video ({out_ext.lstrip('.').upper()})",
                            data=out_b,
                            file_name=f"clearoute_{sanitize_filename(os.path.splitext(video_name)[0])}{out_ext}",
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
    else:
        st.info("Upload a video or click **Load Demo Video** to test video detection.")
