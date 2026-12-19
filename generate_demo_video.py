"""Build the built-in CleaRoute demo video (WebM + MP4) from demo/frames/.

Creates a smooth ~12-second dashcam road-inspection video transitioning through:
  1. Clean asphalt road (0 defects — Clear Road)
  2. Urban street with two potholes (Bad Road)
  3. Urban road with pothole & sewer cover (Mixed defects)
  4. Clean highway stretch (back to Clear Road)

Usage:
    python generate_demo_video.py
"""
import math
import os
import shutil

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.join(BASE_DIR, "demo")
FRAMES_DIR = os.path.join(DEMO_DIR, "frames")
OUT_WEBM = os.path.join(DEMO_DIR, "clearoute_demo.webm")
OUT_MP4 = os.path.join(DEMO_DIR, "clearoute_demo.mp4")

WIDTH, HEIGHT = 960, 540
FPS = 12


def _load_scene(filename):
    path = os.path.join(FRAMES_DIR, filename)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Missing demo scene image: {path}")
    return cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)


def _ken_burns_frame(img, progress, zoom_start=1.0, zoom_end=1.18, pan_x=0.0, pan_y=0.0, t_idx=0):
    """Simulate smooth forward dashcam motion with subtle road vibration."""
    h, w = img.shape[:2]
    zoom = zoom_start + (zoom_end - zoom_start) * progress
    crop_w = int(w / zoom)
    crop_h = int(h / zoom)

    # Smooth subtle vertical/horizontal road micro-motion
    vib_x = math.sin(t_idx * 0.7) * 2.0
    vib_y = math.sin(t_idx * 1.1) * 1.5

    cx = w / 2.0 + pan_x * progress * w + vib_x
    cy = h / 2.0 + pan_y * progress * h + vib_y

    x1 = int(max(0, min(w - crop_w, cx - crop_w / 2.0)))
    y1 = int(max(0, min(h - crop_h, cy - crop_h / 2.0)))

    crop = img[y1 : y1 + crop_h, x1 : x1 + crop_w]
    return cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def _add_dashcam_hud(frame, frame_idx, total_frames, sector_label, speed_kmh):
    """Draw a minimal, non-intrusive dashcam/CCTV overlay."""
    out = frame.copy()
    overlay = out.copy()
    # Thin semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (WIDTH, 32), (10, 15, 28), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)

    # REC dot + camera info
    if (frame_idx // 6) % 2 == 0:
        cv2.circle(out, (18, 16), 5, (48, 59, 255), -1)
    cv2.putText(
        out,
        f"REC  CAM-04 | {sector_label}",
        (32, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )

    sec = frame_idx / float(FPS)
    mm, ss = int(sec // 60), int(sec % 60)
    ms = int((sec - int(sec)) * 10)
    right_text = f"{speed_kmh:02d} km/h  |  00:{mm:02d}:{ss:02d}.{ms}"
    (tw, _th), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(
        out,
        right_text,
        (WIDTH - tw - 14, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )
    return out


def build_demo_videos():
    os.makedirs(DEMO_DIR, exist_ok=True)
    clean_img = _load_scene("road_clean.jpg")
    potholes_img = _load_scene("road_potholes.jpg")
    mixed_img = _load_scene("road_mixed_defects.jpg")

    segments = [
        (clean_img, 30, 1.00, 1.14, 0.00, -0.02, "Sector A - Highway Clear", 48),
        (potholes_img, 42, 1.00, 1.16, -0.01, 0.03, "Sector B - Main St Survey", 32),
        (mixed_img, 42, 1.00, 1.15, 0.02, 0.03, "Sector C - Urban Utility Zone", 28),
        (clean_img, 24, 1.06, 1.18, 0.00, -0.02, "Sector D - Exit Lane Clear", 52),
    ]
    fade_len = 6

    frames = []
    global_idx = 0
    prev_tail = None

    for seg_i, (img, length, z0, z1, px, py, label, speed) in enumerate(segments):
        seg_frames = []
        for i in range(length):
            prog = i / float(max(1, length - 1))
            f = _ken_burns_frame(img, prog, z0, z1, px, py, t_idx=global_idx + i)
            seg_frames.append((f, label, speed))

        if prev_tail is not None:
            for k in range(fade_len):
                alpha = (k + 1) / float(fade_len + 1)
                blended = cv2.addWeighted(prev_tail[k], 1.0 - alpha, seg_frames[k][0], alpha, 0)
                frames.append((blended, label, speed))
            start_idx = fade_len
        else:
            start_idx = 0

        if seg_i < len(segments) - 1:
            keep = seg_frames[start_idx:-fade_len]
            prev_tail = [f for f, _l, _s in seg_frames[-fade_len:]]
        else:
            keep = seg_frames[start_idx:]
            prev_tail = None

        frames.extend(keep)
        global_idx += length

    total = len(frames)
    print(f"Rendering {total} frames ({total / FPS:.1f}s) at {WIDTH}x{HEIGHT} @ {FPS}fps...")

    outputs = [
        (OUT_WEBM, "VP80"),
        (OUT_MP4, "mp4v"),
    ]
    for out_path, codec in outputs:
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*codec), FPS, (WIDTH, HEIGHT)
        )
        if not writer.isOpened():
            print(f"[WARN] Could not open codec {codec} for {out_path}")
            continue
        for idx, (frame, label, speed) in enumerate(frames):
            annotated = _add_dashcam_hud(frame, idx, total, label, speed)
            writer.write(annotated)
        writer.release()
        size_kb = os.path.getsize(out_path) / 1024.0
        print(f"[OK] Saved {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_demo_videos()
