"""Shared utilities for CleaRoute backend, dashboard, and standalone app.

Handles SQLite persistence (with automatic schema migration), YOLO inference,
unique-defect tracking, safe filename sanitization, PDF generation, and
browser-compatible video encoding.
"""
import datetime
import io
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from collections import Counter
from contextlib import closing

import cv2
import numpy as np
import pandas as pd
from fpdf import FPDF
from PIL import Image

from model_utils import BASE_DIR

DB_PATH = os.environ.get(
    "CLEAROUTE_DB_PATH", os.path.join(BASE_DIR, "clearoute_local.db")
)
DEMO_DIR = os.path.join(BASE_DIR, "demo")
DEMO_VIDEO_WEBM = os.path.join(DEMO_DIR, "clearoute_demo.webm")
DEMO_VIDEO_MP4 = os.path.join(DEMO_DIR, "clearoute_demo.mp4")
DEMO_IMAGE_FALLBACK = os.path.join(BASE_DIR, "models", "input", "image.png")

CUSTOM_DEFECT_KEYWORDS = (
    "pothole",
    "drain",
    "sewer",
    "crack",
    "defect",
    "manhole",
    "hole",
    "rut",
)


# ---------------------------------------------------------------------------
# Paths & filenames
# ---------------------------------------------------------------------------
def sanitize_filename(name, max_len=80):
    """Strip characters that are invalid in Windows/POSIX download filenames."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name)).strip(" ._")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "clearoute_report"
    return cleaned[:max_len]


def get_demo_video_path():
    """Return the preferred browser-playable demo video path if present."""
    for path in (DEMO_VIDEO_MP4, DEMO_VIDEO_WEBM):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    return None


def get_demo_preview_video_path():
    """Return WebM demo video first for universal HTML5 browser playback."""
    for path in (DEMO_VIDEO_WEBM, DEMO_VIDEO_MP4):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    return None


def get_sample_images():
    """Return list of (label, path) sample images available for quick testing."""
    samples = []
    frames_dir = os.path.join(DEMO_DIR, "frames")
    if os.path.isdir(frames_dir):
        for fname in sorted(os.listdir(frames_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                label = (
                    os.path.splitext(fname)[0]
                    .replace("_", " ")
                    .replace("road ", "")
                    .title()
                )
                samples.append((f"Demo: {label}", os.path.join(frames_dir, fname)))
    if os.path.isfile(DEMO_IMAGE_FALLBACK):
        samples.append(("Sample: Highway Potholes", DEMO_IMAGE_FALLBACK))
    return samples


def get_model_info(model, model_path):
    """Return metadata describing a loaded YOLO model."""
    names = {}
    if model is not None:
        raw_names = getattr(model, "names", None) or {}
        if isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}
        elif isinstance(raw_names, (list, tuple)):
            names = {i: str(v) for i, v in enumerate(raw_names)}
    lower_names = [v.lower() for v in names.values()]
    is_custom = any(
        kw in cls_name
        for cls_name in lower_names
        for kw in CUSTOM_DEFECT_KEYWORDS
    )
    return {
        "model_path": model_path,
        "model_name": os.path.basename(model_path) if model_path else "None",
        "classes": names,
        "num_classes": len(names),
        "is_custom_model": is_custom,
    }


# ---------------------------------------------------------------------------
# Database (SQLite with automatic column migration)
# ---------------------------------------------------------------------------
def _connect(db_path=None):
    return sqlite3.connect(db_path or DB_PATH, timeout=15)


def init_db(db_path=None):
    """Create traffic_data table and migrate legacy databases safely."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS traffic_data
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  source TEXT,
                  potholes INTEGER,
                  quality TEXT,
                  avg_conf REAL DEFAULT 0.0,
                  details TEXT DEFAULT '[]',
                  frame_index INTEGER DEFAULT 0)"""
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(traffic_data)").fetchall()
        }
        if "avg_conf" not in existing_cols:
            conn.execute(
                "ALTER TABLE traffic_data ADD COLUMN avg_conf REAL DEFAULT 0.0"
            )
        if "details" not in existing_cols:
            conn.execute(
                "ALTER TABLE traffic_data ADD COLUMN details TEXT DEFAULT '[]'"
            )
        if "frame_index" not in existing_cols:
            conn.execute(
                "ALTER TABLE traffic_data ADD COLUMN frame_index INTEGER DEFAULT 0"
            )
        conn.commit()


def save_record(
    source_name,
    detection_count,
    quality_score,
    avg_conf=0.0,
    detections=None,
    frame_index=0,
    db_path=None,
):
    """Insert a single inspection record and return (record_id, timestamp)."""
    init_db(db_path)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    details_json = json.dumps(detections or [])
    with closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            "INSERT INTO traffic_data "
            "(timestamp, source, potholes, quality, avg_conf, details, frame_index) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                current_time,
                source_name,
                int(detection_count),
                quality_score,
                round(float(avg_conf), 4),
                details_json,
                int(frame_index),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid), current_time


def fetch_history(source=None, order="asc", db_path=None):
    """Fetch history records sorted chronologically (asc) or newest-first (desc)."""
    init_db(db_path)
    sort_dir = "DESC" if str(order).lower() == "desc" else "ASC"
    with closing(_connect(db_path)) as conn:
        if source:
            rows = conn.execute(
                "SELECT id, timestamp, source, potholes, quality, avg_conf, details, frame_index "
                f"FROM traffic_data WHERE source = ? ORDER BY id {sort_dir}",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, timestamp, source, potholes, quality, avg_conf, details, frame_index "
                f"FROM traffic_data ORDER BY id {sort_dir}"
            ).fetchall()

    results = []
    for row in rows:
        try:
            dets = json.loads(row[6]) if row[6] else []
        except (TypeError, ValueError):
            dets = []
        results.append(
            {
                "id": row[0],
                "time": row[1],
                "source": row[2],
                "potholes": int(row[3] or 0),
                "status": row[4] or "Good",
                "avg_conf": round(float(row[5] or 0.0), 3),
                "detections": dets,
                "frame_index": int(row[7] or 0),
            }
        )
    return results


def fetch_sources(db_path=None):
    """Return summary rows per source."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """SELECT source,
                      COUNT(*) AS frames,
                      SUM(CASE WHEN potholes > 0 THEN 1 ELSE 0 END) AS bad_frames,
                      MAX(potholes) AS max_defects,
                      MAX(timestamp) AS last_seen
               FROM traffic_data
               GROUP BY source
               ORDER BY MAX(id) DESC"""
        ).fetchall()
    return [
        {
            "source": r[0],
            "frames": int(r[1]),
            "bad_frames": int(r[2] or 0),
            "max_defects": int(r[3] or 0),
            "last_seen": r[4],
        }
        for r in rows
    ]


def delete_history(source=None, db_path=None):
    """Delete all history or only rows matching a specific source."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        if source:
            cursor = conn.execute(
                "DELETE FROM traffic_data WHERE source = ?", (source,)
            )
        else:
            cursor = conn.execute("DELETE FROM traffic_data")
        conn.commit()
        return int(cursor.rowcount)


# ---------------------------------------------------------------------------
# Color palette & Road Health scoring
# ---------------------------------------------------------------------------
CLASS_COLORS_HEX = {
    "pothole": "#ef4444",
    "drain hole": "#f59e0b",
    "sewer cover": "#0ea5e9",
}
DEFAULT_CLASS_COLOR_HEX = "#22c55e"

CLASS_SEVERITY_WEIGHT = {
    "pothole": 18.0,
    "drain hole": 9.0,
    "sewer cover": 5.0,
}


def get_class_color_rgb(label):
    hex_color = CLASS_COLORS_HEX.get(str(label).strip().lower(), DEFAULT_CLASS_COLOR_HEX)
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def get_class_color_hex(label):
    return CLASS_COLORS_HEX.get(str(label).strip().lower(), DEFAULT_CLASS_COLOR_HEX)


def compute_road_health(detections, image_width=0, image_height=0):
    """Compute a deterministic Road Health Score (0-100) and severity grade."""
    if not detections:
        return {
            "health_score": 100,
            "grade": "A",
            "severity": "Good",
            "color": "#22c55e",
            "bbox_area_pct": 0.0,
        }

    img_area = float(image_width * image_height) if (image_width > 0 and image_height > 0) else 0.0
    penalty = 0.0
    total_box_area = 0.0

    for d in detections:
        label = str(d.get("label", "")).strip().lower()
        weight = CLASS_SEVERITY_WEIGHT.get(label, 12.0)
        conf = float(d.get("confidence", 0.5))
        penalty += weight * (0.65 + 0.35 * min(1.0, max(0.0, conf)))

        bbox = d.get("bbox")
        if img_area > 0 and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            bw = max(0.0, float(bbox[2]) - float(bbox[0]))
            bh = max(0.0, float(bbox[3]) - float(bbox[1]))
            box_area = bw * bh
            total_box_area += box_area
            # Larger defects on road add extra severity penalty
            ratio = box_area / img_area
            if label == "pothole":
                penalty += min(28.0, ratio * 160.0)
            else:
                penalty += min(10.0, ratio * 60.0)

    area_pct = round(min(100.0, (total_box_area / img_area) * 100.0), 1) if img_area > 0 else 0.0
    score = int(round(max(0.0, min(100.0, 100.0 - penalty))))

    if score >= 85:
        grade, severity, color = "A", "Good", "#22c55e"
    elif score >= 65:
        grade, severity, color = "B", "Fair", "#eab308"
    elif score >= 40:
        grade, severity, color = "C", "Poor", "#f97316"
    else:
        grade, severity, color = "D", "Critical", "#ef4444"

    return {
        "health_score": score,
        "grade": grade,
        "severity": severity,
        "color": color,
        "bbox_area_pct": area_pct,
    }


def draw_annotations(
    pil_image,
    detections,
    enabled_classes=None,
    min_conf=0.0,
    show_labels=True,
    show_conf=True,
    fill_alpha=0.16,
    thickness=None,
):
    """Render crisp, color-coded bounding boxes and label tags onto an RGB PIL image.

    Returns (annotated_pil, annotated_rgb, filtered_detections).
    """
    base_rgb = np.array(pil_image.convert("RGB"))
    h, w = base_rgb.shape[:2]
    if thickness is None:
        thickness = max(2, int(round(min(w, h) / 260.0)))

    allowed = (
        {str(c).strip().lower() for c in enabled_classes}
        if enabled_classes is not None
        else None
    )

    filtered = []
    for d in detections or []:
        label = str(d.get("label", "defect"))
        conf = float(d.get("confidence", 0.0))
        if conf < float(min_conf):
            continue
        if allowed is not None and label.strip().lower() not in allowed:
            continue
        filtered.append(d)

    if not filtered:
        return Image.fromarray(base_rgb), base_rgb, filtered

    overlay = base_rgb.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.85, w / 1250.0))
    font_thick = 1 if font_scale < 0.6 else 2

    # First pass: soft translucent fill
    for d in filtered:
        bbox = d.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = get_class_color_rgb(d.get("label", ""))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    canvas = cv2.addWeighted(overlay, float(fill_alpha), base_rgb, 1.0 - float(fill_alpha), 0)

    # Second pass: sharp borders & readable label pills
    for d in filtered:
        bbox = d.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        label = str(d.get("label", "defect"))
        conf = float(d.get("confidence", 0.0))
        color = get_class_color_rgb(label)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        # Corner accent ticks for sleek surveillance look
        corner_len = max(8, min(22, int(min(x2 - x1, y2 - y1) * 0.22)))
        c_thick = thickness + 1
        for (cx, cy, dx, dy) in (
            (x1, y1, corner_len, corner_len),
            (x2, y1, -corner_len, corner_len),
            (x1, y2, corner_len, -corner_len),
            (x2, y2, -corner_len, -corner_len),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx, cy), color, c_thick, lineType=cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), color, c_thick, lineType=cv2.LINE_AA)

        if show_labels:
            tag = f"{label} {conf * 100:.0f}%" if show_conf else label
            (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, font_thick)
            pad_x, pad_y = 6, 4
            tag_h = th + baseline + pad_y * 2
            tag_w = tw + pad_x * 2
            ty1 = y1 - tag_h - 2
            if ty1 < 0:
                ty1 = min(h - tag_h - 1, y1 + 4)
            tx1 = max(0, min(w - tag_w - 1, x1))
            cv2.rectangle(canvas, (tx1, ty1), (tx1 + tag_w, ty1 + tag_h), color, -1)
            cv2.putText(
                canvas,
                tag,
                (tx1 + pad_x, ty1 + th + pad_y),
                font,
                font_scale,
                (255, 255, 255),
                font_thick,
                cv2.LINE_AA,
            )

    return Image.fromarray(canvas), canvas, filtered


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def run_detection(model, pil_image, conf=0.25, max_width=1280, show_labels=True, show_conf=True):
    """Run YOLO inference on a PIL RGB image and return structured results.

    Returns a dict with annotated RGB PIL image, counts, class breakdown,
    average confidence, bounding boxes, Road Health Score, and latency.
    """
    import time

    conf = max(0.05, min(0.95, float(conf)))
    work_img = pil_image.convert("RGB")
    if max_width and work_img.width > max_width:
        ratio = max_width / float(work_img.width)
        new_size = (int(max_width), max(1, int(work_img.height * ratio)))
        work_img = work_img.resize(new_size, Image.Resampling.LANCZOS)

    t0 = time.perf_counter()
    results = model(work_img, conf=conf, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = results[0]

    boxes = result.boxes
    detections = []
    class_counts = Counter()
    confs = []

    if boxes is not None and len(boxes) > 0:
        names = result.names or {}
        xyxy_list = boxes.xyxy.tolist()
        for cls_id, c_val, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), xyxy_list
        ):
            label = str(names.get(int(cls_id), str(int(cls_id))))
            conf_f = round(float(c_val), 3)
            confs.append(conf_f)
            class_counts[label] += 1
            detections.append(
                {
                    "label": label,
                    "confidence": conf_f,
                    "bbox": [round(float(v), 1) for v in xyxy],
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    annotated_pil, annotated_rgb, _ = draw_annotations(
        work_img,
        detections,
        show_labels=show_labels,
        show_conf=show_conf,
    )
    health = compute_road_health(detections, work_img.width, work_img.height)
    detection_count = len(detections)
    avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
    quality = "Bad" if detection_count > 0 else "Good"

    return {
        "annotated_image": annotated_pil,
        "annotated_rgb": annotated_rgb,
        "potholes_found": detection_count,
        "road_quality": quality,
        "detections": detections,
        "class_counts": dict(class_counts),
        "avg_confidence": avg_conf,
        "inference_ms": round(elapsed_ms, 1),
        "image_width": work_img.width,
        "image_height": work_img.height,
        **health,
    }


def build_results_zip(items):
    """Package batch-annotated images and a CSV summary into an in-memory ZIP.

    items: list of dicts with keys 'name', 'annotated_image', 'potholes_found',
           'road_quality', 'health_score', 'severity', 'avg_confidence', 'class_counts'.
    """
    buf = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            safe = sanitize_filename(os.path.splitext(item["name"])[0])
            zf.writestr(f"annotated_{safe}.png", pil_to_png_bytes(item["annotated_image"]))
            rows.append(
                {
                    "image": item["name"],
                    "defects": item["potholes_found"],
                    "condition": item["road_quality"],
                    "health_score": item.get("health_score", 100),
                    "severity": item.get("severity", "Good"),
                    "avg_confidence": item.get("avg_confidence", 0.0),
                    "classes": ", ".join(
                        f"{k}:{v}" for k, v in (item.get("class_counts") or {}).items()
                    ),
                }
            )
        summary_df = pd.DataFrame(rows)
        zf.writestr("batch_summary.csv", summary_df.to_csv(index=False).encode("utf-8"))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Analytics helpers
# ---------------------------------------------------------------------------
def calculate_unique_potholes(df):
    """Estimate unique defects from positive frame-to-frame jumps in ASC order."""
    if df is None or df.empty or "potholes" not in df.columns:
        return 0
    ordered = df.copy()
    if "id" in ordered.columns:
        ordered = ordered.sort_values("id", ascending=True)
    series = pd.to_numeric(ordered["potholes"], errors="coerce").fillna(0)
    diffs = series.diff().fillna(series.iloc[0])
    return int(diffs[diffs > 0].sum())


def aggregate_class_counts(df):
    """Count total detections per class across dataframe rows."""
    totals = Counter()
    if df is None or df.empty or "detections" not in df.columns:
        return dict(totals)
    for dets in df["detections"]:
        if isinstance(dets, str):
            try:
                dets = json.loads(dets)
            except ValueError:
                dets = []
        if isinstance(dets, list):
            for item in dets:
                if isinstance(item, dict) and "label" in item:
                    totals[str(item["label"])] += 1
    return dict(totals)


def _latin1(text):
    """Safely convert any string to latin-1 for FPDF 1.x."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def generate_pdf(dataframe, source_name):
    """Generate a clean, Windows-safe PDF audit report using fpdf 1.x / 2.x."""
    ordered = dataframe.copy()
    if "id" in ordered.columns:
        ordered = ordered.sort_values("id", ascending=True)

    unique_defects = calculate_unique_potholes(ordered)
    total_frames = len(ordered)
    bad_frames = int((ordered["potholes"] > 0).sum()) if total_frames else 0
    good_frames = total_frames - bad_frames
    defect_rate = (bad_frames / total_frames * 100.0) if total_frames else 0.0
    max_defects = int(ordered["potholes"].max()) if total_frames else 0
    class_totals = aggregate_class_counts(ordered)
    avg_health_scores = [
        compute_road_health(d if isinstance(d, list) else [])["health_score"]
        for d in ordered.get("detections", [[] for _ in range(total_frames)])
    ]
    avg_health = int(round(sum(avg_health_scores) / len(avg_health_scores))) if avg_health_scores else 100
    if avg_health >= 85:
        avg_grade = "A (Good)"
    elif avg_health >= 65:
        avg_grade = "B (Fair)"
    elif avg_health >= 40:
        avg_grade = "C (Poor)"
    else:
        avg_grade = "D (Critical)"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(11, 18, 32)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_fill_color(14, 165, 233)
    pdf.rect(0, 32, 210, 2, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", style="B", size=18)
    pdf.set_xy(10, 7)
    pdf.cell(0, 10, _latin1("CleaRoute Pro - Road Infrastructure Audit Report"), ln=True)
    pdf.set_font("Arial", size=10)
    pdf.set_xy(10, 18)
    pdf.cell(
        0,
        8,
        _latin1(
            f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
            f"Source: {str(source_name)[:75]}"
        ),
        ln=True,
    )

    pdf.ln(14)
    pdf.set_text_color(15, 23, 42)

    # KPI Summary grid
    pdf.set_font("Arial", style="B", size=12)
    pdf.cell(0, 8, "Executive Summary", ln=True)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(241, 245, 249)

    kpis = [
        ("Road Health", f"{avg_health}/100  {avg_grade}"),
        ("Frames Analyzed", str(total_frames)),
        ("Est. Unique Defects", f"{unique_defects} (peak {max_defects})"),
        ("Defect Rate", f"{defect_rate:.1f}% ({bad_frames} bad / {good_frames} ok)"),
    ]
    col_w = 47.5
    pdf.set_font("Arial", style="B", size=9)
    for label, _val in kpis:
        pdf.cell(col_w, 7, _latin1(label), border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_font("Arial", size=10)
    for _label, val in kpis:
        pdf.cell(col_w, 9, _latin1(val), border=1, align="C")
    pdf.ln(12)

    # Class breakdown
    if class_totals:
        pdf.set_font("Arial", style="B", size=12)
        pdf.cell(0, 8, "Detections by Class", ln=True)
        pdf.set_font("Arial", size=10)
        for cls_name, cnt in sorted(class_totals.items(), key=lambda x: -x[1]):
            pdf.cell(0, 7, _latin1(f"- {cls_name}: {cnt} detection(s)"), ln=True)
        pdf.ln(4)

    # Frame log table
    pdf.set_font("Arial", style="B", size=12)
    pdf.cell(0, 8, "Inspection Log", ln=True)

    headers = [("Seq", 16), ("Timestamp", 44), ("Defects", 22), ("Avg Conf", 26), ("Condition", 32), ("Classes", 50)]
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", style="B", size=9)
    for title, width in headers:
        pdf.cell(width, 8, title, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Arial", size=8)
    for idx, (_row_idx, row) in enumerate(ordered.iterrows(), start=1):
        if idx > 250:
            pdf.set_font("Arial", style="I", size=9)
            pdf.cell(
                0,
                8,
                _latin1(
                    f"... truncated at 250 rows ({total_frames - 250} additional rows available in CSV export)."
                ),
                ln=True,
            )
            break

        fill = idx % 2 == 0
        pdf.set_fill_color(248, 250, 252)
        dets = row.get("detections", [])
        if isinstance(dets, list) and dets:
            c_counts = Counter(d.get("label", "?") for d in dets if isinstance(d, dict))
            cls_summary = ", ".join(f"{k}:{v}" for k, v in c_counts.items())
        else:
            cls_summary = "-"

        avg_conf = row.get("avg_conf", 0.0)
        conf_str = f"{float(avg_conf) * 100:.1f}%" if avg_conf else "-"
        status_str = "Bad Road" if int(row["potholes"]) > 0 else "Clear Road"

        pdf.cell(16, 7, str(idx), border=1, align="C", fill=fill)
        pdf.cell(44, 7, _latin1(str(row["time"])), border=1, align="C", fill=fill)
        pdf.cell(22, 7, str(int(row["potholes"])), border=1, align="C", fill=fill)
        pdf.cell(26, 7, conf_str, border=1, align="C", fill=fill)
        pdf.cell(32, 7, status_str, border=1, align="C", fill=fill)
        pdf.cell(50, 7, _latin1(cls_summary[:30]), border=1, align="L", fill=fill)
        pdf.ln()

    output = pdf.output(dest="S")
    if isinstance(output, (bytes, bytearray)):
        return bytes(output)
    return output.encode("latin-1", "replace")


# ---------------------------------------------------------------------------
# Browser-compatible video writer
# ---------------------------------------------------------------------------
class BrowserVideoWriter:
    """Writes RGB numpy frames into a browser-playable WebM (VP80) video.

    Falls back to MP4 (mp4v) if VP80 is unavailable in the local OpenCV build.
    """

    def __init__(self, fps=5.0):
        self.fps = max(1.0, float(fps))
        self.writer = None
        self.path = None
        self.ext = None
        self.size = None
        self.frames_written = 0

    def _open(self, width, height):
        # Ensure even dimensions for video codecs
        width = max(2, width - (width % 2))
        height = max(2, height - (height % 2))
        self.size = (width, height)

        for codec, ext in (("VP80", ".webm"), ("VP90", ".webm"), ("mp4v", ".mp4")):
            fd, path = tempfile.mkstemp(prefix="clearoute_out_", suffix=ext)
            os.close(fd)
            writer = cv2.VideoWriter(
                path,
                cv2.VideoWriter_fourcc(*codec),
                self.fps,
                (width, height),
            )
            if writer.isOpened():
                self.writer = writer
                self.path = path
                self.ext = ext
                return True
            writer.release()
            try:
                os.unlink(path)
            except OSError:
                pass
        return False

    def write_rgb(self, frame_rgb):
        if frame_rgb is None:
            return False
        h, w = frame_rgb.shape[:2]
        if self.writer is None:
            if not self._open(w, h):
                return False
        tw, th = self.size
        if (w, h) != (tw, th):
            frame_rgb = cv2.resize(frame_rgb, (tw, th), interpolation=cv2.INTER_AREA)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self.writer.write(frame_bgr)
        self.frames_written += 1
        return True

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.path and os.path.isfile(self.path) and self.frames_written > 0:
            return self.path, self.ext
        if self.path:
            try:
                os.unlink(self.path)
            except OSError:
                pass
        return None, None


def pil_to_jpeg_bytes(pil_img, quality=88):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def pil_to_png_bytes(pil_img):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
