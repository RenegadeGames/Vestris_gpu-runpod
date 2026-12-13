"""
Vestris RunPod Serverless GPU 3D Dance Tracker Worker (RTX 4090 / L4 / A4000 · $0 idle)
========================================================================================
Standard RunPod Serverless handler using `runpod.serverless.start`.
Receives `{ "input": { "videoBase64": "...", "fps": 24, "subjectOutline": {...} } }`
and returns exact 3D + 2D dancer frames directly to Vestris.
"""

from __future__ import annotations

import base64
import math
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

import cv2
import mediapipe as mp
import runpod
import torch
from ultralytics import YOLO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

print(f"[Vestris RunPod Worker] Booting on {GPU_NAME} ({DEVICE})...")
yolo_pose = YOLO("yolov8x-pose.pt")
mp_pose = mp.solutions.pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.45,
    min_tracking_confidence=0.45,
)
print(f"[Vestris RunPod Worker] Ready on {GPU_NAME}")


def _crop_outline_box(
    frame_w: int, frame_h: int, outline: Optional[Dict[str, Any]]
) -> Optional[tuple[int, int, int, int]]:
    if not outline or not isinstance(outline, dict):
        return None
    try:
        min_x = max(0.0, min(0.95, float(outline.get("minX", 0.0))))
        max_x = max(min_x + 0.05, min(1.0, float(outline.get("maxX", 1.0))))
        min_y = max(0.0, min(0.95, float(outline.get("minY", 0.0))))
        max_y = max(min_y + 0.05, min(1.0, float(outline.get("maxY", 1.0))))
        pad_x = (max_x - min_x) * 0.22
        pad_y = (max_y - min_y) * 0.16
        x0 = max(0, int((min_x - pad_x) * frame_w))
        y0 = max(0, int((min_y - pad_y) * frame_h))
        x1 = min(frame_w, int((max_x + pad_x) * frame_w))
        y1 = min(frame_h, int((max_y + pad_y) * frame_h))
        if (x1 - x0) >= 48 and (y1 - y0) >= 64:
            return (x0, y0, x1, y1)
    except Exception:
        return None
    return None


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    job_input = event.get("input") or {}

    if job_input.get("ping") is True:
        return {
            "ok": True,
            "mode": "runpod-serverless",
            "gpu": GPU_NAME,
            "engine": "YOLOv8x-Pose + Heavy-3D-GPU (RunPod)",
        }

    video_b64 = job_input.get("videoBase64")
    if not isinstance(video_b64, str) or len(video_b64) < 32:
        return {"ok": False, "error": "Missing videoBase64 input."}
    if len(video_b64) > 85_000_000:
        return {"ok": False, "error": "Video exceeds 60MB payload limit."}

    video_bytes = base64.b64decode(video_b64)
    target_fps = float(job_input.get("fps", 24))
    outline = job_input.get("subjectOutline")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()

        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            return {"ok": False, "error": "Could not decode uploaded video file."}

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(src_fps) or src_fps < 5 or src_fps > 120:
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        aspect = vw / max(1, vh)

        step = max(1, int(round(src_fps / max(8.0, min(30.0, target_fps)))))
        max_samples = 450
        if total_frames > 0 and (total_frames / step) > max_samples:
            step = max(1, int(math.ceil(total_frames / max_samples)))

        frames_out: List[Dict[str, Any]] = []
        prev_center: Optional[tuple[float, float]] = None
        if outline and isinstance(outline, dict):
            try:
                prev_center = (
                    (float(outline["minX"]) + float(outline["maxX"])) * 0.5 * vw,
                    (float(outline["minY"]) + float(outline["maxY"])) * 0.5 * vh,
                )
            except Exception:
                prev_center = None

        frame_idx = 0
        detected_count = 0

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            time_sec = frame_idx / src_fps
            y_res = yolo_pose.predict(bgr, device=DEVICE, verbose=False, conf=0.32)
            crop_box = _crop_outline_box(vw, vh, outline) if frame_idx == 0 else None

            if y_res and len(y_res[0].boxes) > 0:
                boxes_xyxy = y_res[0].boxes.xyxy.cpu().numpy()
                confs = y_res[0].boxes.conf.cpu().numpy()
                best_i = 0
                best_score = -1e9
                for bi, box in enumerate(boxes_xyxy):
                    bx0, by0, bx1, by1 = box
                    cx = (bx0 + bx1) * 0.5
                    cy = (by0 + by1) * 0.5
                    area = max(1.0, (bx1 - bx0) * (by1 - by0)) / max(1.0, vw * vh)
                    score = float(confs[bi]) * 1.4 + area * 1.2
                    if prev_center is not None:
                        dist = math.hypot(
                            (cx - prev_center[0]) / max(1, vw),
                            (cy - prev_center[1]) / max(1, vh),
                        )
                        score -= dist * 3.8
                    if score > best_score:
                        best_score = score
                        best_i = bi
                bx0, by0, bx1, by1 = boxes_xyxy[best_i]
                prev_center = ((bx0 + bx1) * 0.5, (by0 + by1) * 0.5)
                pad_w = (bx1 - bx0) * 0.25
                pad_h = (by1 - by0) * 0.16
                crop_box = (
                    max(0, int(bx0 - pad_w)),
                    max(0, int(by0 - pad_h)),
                    min(vw, int(bx1 + pad_w)),
                    min(vh, int(by1 + pad_h)),
                )

            if crop_box is not None:
                x0, y0, x1, y1 = crop_box
                roi_bgr = bgr[y0:y1, x0:x1]
            else:
                x0, y0, x1, y1 = 0, 0, vw, vh
                roi_bgr = bgr

            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            res = mp_pose.process(roi_rgb)

            img_lm = None
            world_lm = None
            conf = 0.0

            if res.pose_landmarks and res.pose_world_landmarks:
                rw = max(1, x1 - x0)
                rh = max(1, y1 - y0)
                img_lm = []
                world_lm = []
                vis_sum = 0.0
                for lm_i, lm_w in zip(
                    res.pose_landmarks.landmark, res.pose_world_landmarks.landmark
                ):
                    full_x = (x0 + lm_i.x * rw) / max(1, vw)
                    full_y = (y0 + lm_i.y * rh) / max(1, vh)
                    v = float(lm_i.visibility)
                    vis_sum += v
                    img_lm.append(
                        {
                            "x": round(full_x, 5),
                            "y": round(full_y, 5),
                            "z": round(float(lm_i.z), 5),
                            "visibility": round(v, 3),
                        }
                    )
                    world_lm.append(
                        {
                            "x": round(float(lm_w.x), 5),
                            "y": round(float(lm_w.y), 5),
                            "z": round(float(lm_w.z), 5),
                            "visibility": round(v, 3),
                        }
                    )
                conf = vis_sum / max(1, len(img_lm))
                detected_count += 1

            frames_out.append(
                {
                    "timeSec": round(time_sec, 4),
                    "confidence": round(conf, 3),
                    "imageLandmarks": img_lm,
                    "worldLandmarks": world_lm,
                }
            )
            frame_idx += 1

        cap.release()

    duration_sec = max(
        0.5, frames_out[-1]["timeSec"] if frames_out else (total_frames / src_fps)
    )
    for i, f in enumerate(frames_out):
        f["t"] = round(i / max(1, len(frames_out) - 1), 5)

    return {
        "ok": True,
        "engine": "YOLOv8x-Pose + Heavy-3D-GPU (RunPod)",
        "gpu": GPU_NAME,
        "durationSec": round(duration_sec, 3),
        "aspect": round(aspect, 4),
        "fps": round(len(frames_out) / max(0.5, duration_sec), 2),
        "totalFrames": len(frames_out),
        "detectedFrames": detected_count,
        "elapsedSec": round(time.time() - t0, 2),
        "frames": frames_out,
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
