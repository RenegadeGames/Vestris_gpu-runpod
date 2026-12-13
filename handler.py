"""
Vestris RunPod Serverless Dual-Engine 3D Dance Tracker Worker
=============================================================
Supports BOTH engines on one RunPod Serverless GPU (RTX 3090 / 4090 / L4 · $0 idle):
  1) GVHMR Pro (World-Grounded SMPL-X + ViTPose-Huge + HMR2 + YOLOv8x):
     Uses your private Google Drive SMPL_ZIP_URL & SMPLX_ZIP_URL env vars on RunPod
     plus official GVHMR checkpoints for gravity-locked feet & 3D body recovery.
  2) Fast GPU (YOLOv8x-Pose + MediaPipe Heavy 3D Pose):
     Instant 3–5 second per-clip tracking with automatic fallback if GVHMR is not
     configured yet or encounters any issue on a clip.
"""

from __future__ import annotations

import base64
import glob
import math
import os
import shutil
import subprocess
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import runpod

GVHMR_DIR = Path(os.environ.get("GVHMR_DIR", "/app/GVHMR"))
CKPT_ROOT = GVHMR_DIR / "inputs" / "checkpoints"

_FAST_MODELS_LOADED = False
_YOLO_POSE = None
_MP_POSE = None
_FAST_LOAD_ERROR: Optional[str] = None

_GVHMR_PREP_DONE = False
_GVHMR_READY = False
_GVHMR_STATUS_MSG = "Not initialized yet"


def _get_device_and_gpu() -> Tuple[str, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", torch.cuda.get_device_name(0)
        return "cpu", "CPU"
    except Exception as exc:
        return "cpu", f"CPU (torch import error: {exc})"


def _is_safe_https_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme == "https" and bool(parsed.netloc)
    except Exception:
        return False


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep):
                continue
            zf.extract(member, dest_dir)


def _download_private_zip(url: str, out_zip: Path) -> None:
    import gdown

    cleaned = url.strip()
    if not _is_safe_https_url(cleaned):
        raise ValueError("Only https:// URLs are allowed for SMPL/SMPL-X archives.")
    if "drive.google.com" in cleaned or "docs.google.com" in cleaned:
        res = gdown.download(url=cleaned, output=str(out_zip), quiet=False, fuzzy=True)
        if not res or not out_zip.exists() or out_zip.stat().st_size < 10_000:
            raise RuntimeError(
                "Google Drive download failed — ensure the zip is shared as 'Anyone with the link (Viewer)'."
            )
    else:
        import urllib.request

        urllib.request.urlretrieve(cleaned, str(out_zip))
        if not out_zip.exists() or out_zip.stat().st_size < 10_000:
            raise RuntimeError("Downloaded SMPL archive was empty or invalid.")


def _place_smpl_files(extract_dir: Path, target_dir: Path, kind: str) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    placed = 0
    for root, _, files in os.walk(extract_dir):
        for fname in files:
            low = fname.lower()
            src = Path(root) / fname
            if kind == "smpl" and low.endswith(".pkl"):
                if "neutral" in low:
                    shutil.copy2(src, target_dir / "SMPL_NEUTRAL.pkl")
                    placed += 1
                elif "female" in low:
                    shutil.copy2(src, target_dir / "SMPL_FEMALE.pkl")
                    placed += 1
                elif "male" in low:
                    shutil.copy2(src, target_dir / "SMPL_MALE.pkl")
                    placed += 1
            elif kind == "smplx" and (low.endswith(".npz") or low.endswith(".pkl")):
                ext = ".npz" if low.endswith(".npz") else ".pkl"
                if "neutral" in low:
                    shutil.copy2(src, target_dir / f"SMPLX_NEUTRAL{ext}")
                    placed += 1
                elif "female" in low:
                    shutil.copy2(src, target_dir / f"SMPLX_FEMALE{ext}")
                    placed += 1
                elif "male" in low:
                    shutil.copy2(src, target_dir / f"SMPLX_MALE{ext}")
                    placed += 1
    return placed


def _ensure_gvhmr_assets() -> Tuple[bool, str]:
    global _GVHMR_PREP_DONE, _GVHMR_READY, _GVHMR_STATUS_MSG
    if _GVHMR_PREP_DONE:
        return _GVHMR_READY, _GVHMR_STATUS_MSG

    _GVHMR_PREP_DONE = True
    if not GVHMR_DIR.exists():
        _GVHMR_READY = False
        _GVHMR_STATUS_MSG = "GVHMR repo not installed in container."
        return _GVHMR_READY, _GVHMR_STATUS_MSG

    smpl_url = os.environ.get("SMPL_ZIP_URL", "").strip()
    smplx_url = os.environ.get("SMPLX_ZIP_URL", "").strip()
    smpl_dir = CKPT_ROOT / "body_models" / "smpl"
    smplx_dir = CKPT_ROOT / "body_models" / "smplx"

    try:
        # 1) Fetch user's private SMPL + SMPL-X zips if not already placed
        if not (smpl_dir / "SMPL_NEUTRAL.pkl").exists():
            if not smpl_url:
                _GVHMR_READY = False
                _GVHMR_STATUS_MSG = "SMPL_ZIP_URL env var is not set on RunPod."
                return _GVHMR_READY, _GVHMR_STATUS_MSG
            with tempfile.TemporaryDirectory() as td:
                zp = Path(td) / "smpl.zip"
                ex = Path(td) / "ex"
                ex.mkdir()
                print("[Vestris GVHMR] Downloading private SMPL archive...")
                _download_private_zip(smpl_url, zp)
                _safe_extract_zip(zp, ex)
                cnt = _place_smpl_files(ex, smpl_dir, "smpl")
                print(f"[Vestris GVHMR] Installed {cnt} SMPL body model file(s).")

        if not (smplx_dir / "SMPLX_NEUTRAL.npz").exists() and not (smplx_dir / "SMPLX_NEUTRAL.pkl").exists():
            if not smplx_url:
                _GVHMR_READY = False
                _GVHMR_STATUS_MSG = "SMPLX_ZIP_URL env var is not set on RunPod."
                return _GVHMR_READY, _GVHMR_STATUS_MSG
            with tempfile.TemporaryDirectory() as td:
                zp = Path(td) / "smplx.zip"
                ex = Path(td) / "ex"
                ex.mkdir()
                print("[Vestris GVHMR] Downloading private SMPL-X archive...")
                _download_private_zip(smplx_url, zp)
                _safe_extract_zip(zp, ex)
                cnt = _place_smpl_files(ex, smplx_dir, "smplx")
                print(f"[Vestris GVHMR] Installed {cnt} SMPL-X body model file(s).")

        if not (smpl_dir / "SMPL_NEUTRAL.pkl").exists():
            _GVHMR_READY = False
            _GVHMR_STATUS_MSG = "SMPL_NEUTRAL.pkl not found inside SMPL_ZIP_URL archive."
            return _GVHMR_READY, _GVHMR_STATUS_MSG

        # 2) Ensure GVHMR open checkpoints exist (HuggingFace mirror first, then official GDrive folder)
        needed = [
            CKPT_ROOT / "gvhmr" / "gvhmr_siga24_release.ckpt",
            CKPT_ROOT / "vitpose" / "vitpose-h-multi-coco.pth",
            CKPT_ROOT / "hmr2" / "epoch=10-step=25000.ckpt",
            CKPT_ROOT / "yolo" / "yolov8x.pt",
        ]
        missing = [p for p in needed if not p.exists()]
        if missing:
            print(f"[Vestris GVHMR] Fetching {len(missing)} GVHMR checkpoint(s)...")
            CKPT_ROOT.mkdir(parents=True, exist_ok=True)
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    repo_id="camenduru/GVHMR",
                    local_dir=str(CKPT_ROOT),
                    allow_patterns=[
                        "gvhmr/*",
                        "vitpose/*",
                        "hmr2/*",
                        "yolo/*",
                        "dpvo/*",
                    ],
                )
            except Exception as hf_err:
                print(f"[Vestris GVHMR] HF mirror fallback ({hf_err}); trying official GDrive folder...")
                import gdown

                gdown.download_folder(
                    url="https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD?usp=drive_link",
                    output=str(CKPT_ROOT),
                    quiet=False,
                    remaining_ok=True,
                )

        still_missing = [p.name for p in needed if not p.exists()]
        if still_missing:
            _GVHMR_READY = False
            _GVHMR_STATUS_MSG = f"Missing GVHMR checkpoints: {', '.join(still_missing)}"
            return _GVHMR_READY, _GVHMR_STATUS_MSG

        _GVHMR_READY = True
        _GVHMR_STATUS_MSG = "GVHMR Pro (SMPL-X + ViTPose-Huge + HMR2) ready"
        print(f"[Vestris GVHMR] {_GVHMR_STATUS_MSG}")
        return _GVHMR_READY, _GVHMR_STATUS_MSG
    except Exception as exc:
        _GVHMR_READY = False
        _GVHMR_STATUS_MSG = f"GVHMR setup failed: {exc}"
        print(f"[Vestris GVHMR] {_GVHMR_STATUS_MSG}")
        return _GVHMR_READY, _GVHMR_STATUS_MSG


def _ensure_fast_models() -> Tuple[Any, Any, Optional[str]]:
    global _FAST_MODELS_LOADED, _YOLO_POSE, _MP_POSE, _FAST_LOAD_ERROR
    if _FAST_MODELS_LOADED:
        return _YOLO_POSE, _MP_POSE, _FAST_LOAD_ERROR

    _FAST_MODELS_LOADED = True
    device, gpu_name = _get_device_and_gpu()
    try:
        from ultralytics import YOLO

        print(f"[Vestris RunPod Worker] Loading YOLOv8x-Pose on {gpu_name} ({device})...")
        _YOLO_POSE = YOLO("yolov8x-pose.pt")
    except Exception as exc:
        _FAST_LOAD_ERROR = f"YOLO load failed: {exc}"
        print(f"[Vestris RunPod Worker] {_FAST_LOAD_ERROR}")

    try:
        import mediapipe as mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            _MP_POSE = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            print("[Vestris RunPod Worker] MediaPipe Heavy 3D Pose ready.")
    except Exception as exc:
        print(f"[Vestris RunPod Worker] MediaPipe load warning: {exc}")

    return _YOLO_POSE, _MP_POSE, _FAST_LOAD_ERROR


def _smpl24_to_mp33(
    joints_global: Any,
    joints_incam: Any,
    K: Optional[Any],
    vw: int,
    vh: int,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """
    Convert SMPL/SMPL-X 3D joint array (first 24 canonical SMPL joints) for 1 frame
    into Vestris's 33-landmark world + image format.
    SMPL joint order:
      0 pelvis, 1 L_hip, 2 R_hip, 3 spine1, 4 L_knee, 5 R_knee, 6 spine2,
      7 L_ankle, 8 R_ankle, 9 spine3, 10 L_foot, 11 R_foot, 12 neck,
      13 L_collar, 14 R_collar, 15 head, 16 L_shoulder, 17 R_shoulder,
      18 L_elbow, 19 R_elbow, 20 L_wrist, 21 R_wrist, 22 L_hand, 23 R_hand
    """
    smpl_to_mp = {
        15: 0,   # head -> nose
        16: 11,  # L_shoulder
        17: 12,  # R_shoulder
        18: 13,  # L_elbow
        19: 14,  # R_elbow
        20: 15,  # L_wrist
        21: 16,  # R_wrist
        22: 19,  # L_hand -> L_index
        23: 20,  # R_hand -> R_index
        1: 23,   # L_hip
        2: 24,   # R_hip
        4: 25,   # L_knee
        5: 26,   # R_knee
        7: 27,   # L_ankle
        8: 28,   # R_ankle
        10: 31,  # L_foot -> L_foot_index
        11: 32,  # R_foot -> R_foot_index
    }

    pelvis_g = joints_global[0]
    world_lm = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(33)]
    img_lm = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0} for _ in range(33)]

    fx = float(K[0, 0]) if K is not None else float(max(vw, vh))
    fy = float(K[1, 1]) if K is not None else float(max(vw, vh))
    cx = float(K[0, 2]) if K is not None else vw * 0.5
    cy = float(K[1, 2]) if K is not None else vh * 0.5

    def _proj(pt3: Any) -> Tuple[float, float, float]:
        z = max(0.25, float(pt3[2]))
        u = (fx * float(pt3[0]) / z + cx) / max(1, vw)
        v = (fy * float(pt3[1]) / z + cy) / max(1, vh)
        return max(-0.2, min(1.2, u)), max(-0.2, min(1.2, v)), float(pt3[2])

    for si, mi in smpl_to_mp.items():
        if si >= len(joints_global):
            continue
        # GVHMR world coords: Y-up (+Y up); MediaPipe world coords: Y-down (+Y down)
        rel = joints_global[si] - pelvis_g
        world_lm[mi] = {
            "x": round(float(rel[0]), 5),
            "y": round(float(-rel[1]), 5),
            "z": round(float(-rel[2]), 5),
            "visibility": 0.96,
        }
        u, v, zc = _proj(joints_incam[si])
        img_lm[mi] = {
            "x": round(u, 5),
            "y": round(v, 5),
            "z": round(float(rel[2]), 5),
            "visibility": 0.96,
        }

    # Fill heels & ears cleanly from ankles / head so feet & head orientation stay crisp
    for ankle_i, heel_i in ((27, 29), (28, 30)):
        world_lm[heel_i] = {**world_lm[ankle_i], "y": round(world_lm[ankle_i]["y"] + 0.04, 5)}
        img_lm[heel_i] = {**img_lm[ankle_i], "y": round(min(1.0, img_lm[ankle_i]["y"] + 0.015), 5)}
    for ear_i, sign in ((7, -1.0), (8, 1.0)):
        world_lm[ear_i] = {**world_lm[0], "x": round(world_lm[0]["x"] + sign * 0.07, 5)}
        img_lm[ear_i] = {**img_lm[0], "x": round(img_lm[0]["x"] + sign * 0.015, 5)}

    return img_lm, world_lm


def _run_gvhmr_video(
    video_path: Path,
    vw: int,
    vh: int,
    src_fps: float,
    static_cam: bool = True,
) -> Dict[str, Any]:
    """Run official ZJU3DV GVHMR inference and extract exact world-grounded SMPL 3D joints."""
    import smplx
    import torch

    _, gpu_name = _get_device_and_gpu()

    with tempfile.TemporaryDirectory() as out_dir:
        cmd = [
            "python",
            str(GVHMR_DIR / "tools" / "demo" / "demo.py"),
            f"--video={str(video_path)}",
            f"--output_root={out_dir}",
        ]
        if static_cam:
            cmd.append("-s")
        print(f"[Vestris GVHMR] Running: {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            cwd=str(GVHMR_DIR),
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"GVHMR demo failed (exit {proc.returncode}): {err_tail}")

        pt_files = glob.glob(os.path.join(out_dir, "**", "hmr4d_results.pt"), recursive=True)
        if not pt_files:
            raise RuntimeError("GVHMR finished without producing hmr4d_results.pt")

        res = torch.load(pt_files[0], map_location="cpu")
        sp_global = res.get("smpl_params_global") or res.get("pred_smpl_params_global")
        sp_incam = res.get("smpl_params_incam") or res.get("pred_smpl_params_incam") or sp_global
        K_full = res.get("K_fullimg")
        if sp_global is None:
            raise RuntimeError("hmr4d_results.pt missing smpl_params_global")

        smpl_model_path = CKPT_ROOT / "body_models" / "smpl"
        bm = smplx.create(
            model_path=str(smpl_model_path.parent),
            model_type="smpl",
            gender="neutral",
            batch_size=1,
        )

        body_pose_g = sp_global["body_pose"].float()
        orient_g = sp_global["global_orient"].float()
        transl_g = sp_global["transl"].float()
        betas_g = sp_global["betas"].float()

        body_pose_c = sp_incam["body_pose"].float()
        orient_c = sp_incam["global_orient"].float()
        transl_c = sp_incam["transl"].float()
        betas_c = sp_incam["betas"].float()

        n_frames = int(body_pose_g.shape[0])
        frames_out: List[Dict[str, Any]] = []
        K_np = K_full[0].cpu().numpy() if isinstance(K_full, torch.Tensor) and K_full.ndim == 3 else (
            K_full.cpu().numpy() if isinstance(K_full, torch.Tensor) else None
        )

        with torch.no_grad():
            for i in range(n_frames):
                b_g = betas_g[i : i + 1, :10] if betas_g.ndim == 2 else betas_g[:1, :10]
                out_g = bm(
                    global_orient=orient_g[i : i + 1],
                    body_pose=body_pose_g[i : i + 1],
                    betas=b_g,
                    transl=transl_g[i : i + 1],
                )
                b_c = betas_c[i : i + 1, :10] if betas_c.ndim == 2 else betas_c[:1, :10]
                out_c = bm(
                    global_orient=orient_c[i : i + 1],
                    body_pose=body_pose_c[i : i + 1],
                    betas=b_c,
                    transl=transl_c[i : i + 1],
                )
                j_g = out_g.joints[0, :24].cpu().numpy()
                j_c = out_c.joints[0, :24].cpu().numpy()
                img_lm, world_lm = _smpl24_to_mp33(j_g, j_c, K_np, vw, vh)
                frames_out.append(
                    {
                        "t": round(i / max(1, n_frames - 1), 5),
                        "timeSec": round(i / max(1.0, src_fps), 4),
                        "confidence": 0.96,
                        "imageLandmarks": img_lm,
                        "worldLandmarks": world_lm,
                    }
                )

        duration_sec = max(0.5, n_frames / max(1.0, src_fps))
        return {
            "ok": True,
            "engine": "GVHMR Pro (SMPL-X + ViTPose-Huge + HMR2)",
            "gpu": gpu_name,
            "durationSec": round(duration_sec, 3),
            "aspect": round(vw / max(1, vh), 4),
            "fps": round(n_frames / duration_sec, 2),
            "totalFrames": n_frames,
            "detectedFrames": n_frames,
            "frames": frames_out,
        }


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


def _coco17_to_mp33(
    kpts_xy: Any, kpts_conf: Any, vw: int, vh: int
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], float]:
    coco_to_mp = {
        0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12,
        7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24,
        13: 25, 14: 26, 15: 27, 16: 28,
    }
    img_lm = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0} for _ in range(33)]
    vis_vals: List[float] = []
    for ci, mi in coco_to_mp.items():
        if ci < len(kpts_xy):
            kx = float(kpts_xy[ci][0]) / max(1, vw)
            ky = float(kpts_xy[ci][1]) / max(1, vh)
            kc = float(kpts_conf[ci]) if kpts_conf is not None and ci < len(kpts_conf) else 0.75
            img_lm[mi] = {"x": round(kx, 5), "y": round(ky, 5), "z": 0.0, "visibility": round(kc, 3)}
            vis_vals.append(kc)

    for ankle_i, foot_i, heel_i in ((27, 31, 29), (28, 32, 30)):
        a = img_lm[ankle_i]
        img_lm[foot_i] = {**a, "y": round(min(1.0, a["y"] + 0.03), 5)}
        img_lm[heel_i] = {**a, "y": round(min(1.0, a["y"] + 0.02), 5)}

    hip_x = 0.5 * (img_lm[23]["x"] + img_lm[24]["x"])
    hip_y = 0.5 * (img_lm[23]["y"] + img_lm[24]["y"])
    sh_y = 0.5 * (img_lm[11]["y"] + img_lm[12]["y"])
    torso_h = max(0.08, abs(hip_y - sh_y))
    scale_m = 0.52 / torso_h
    aspect = vw / max(1, vh)

    world_lm = [
        {
            "x": round((p["x"] - hip_x) * aspect * scale_m, 5),
            "y": round((p["y"] - hip_y) * scale_m, 5),
            "z": 0.0,
            "visibility": p["visibility"],
        }
        for p in img_lm
    ]
    return img_lm, world_lm, sum(vis_vals) / max(1, len(vis_vals))


def _run_fast_gpu_video(
    video_path: Path,
    target_fps: float,
    outline: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    import cv2

    device, gpu_name = _get_device_and_gpu()
    yolo_pose, mp_pose, load_err = _ensure_fast_models()
    if yolo_pose is None and mp_pose is None:
        raise RuntimeError(load_err or "No fast GPU pose model available.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not decode uploaded video file.")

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
        crop_box = _crop_outline_box(vw, vh, outline) if frame_idx == 0 else None
        best_kpts_xy = None
        best_kpts_conf = None

        if yolo_pose is not None:
            try:
                y_res = yolo_pose.predict(bgr, device=device, verbose=False, conf=0.30)
            except Exception:
                y_res = yolo_pose.predict(bgr, device="cpu", verbose=False, conf=0.30)

            if y_res and y_res[0].boxes is not None and len(y_res[0].boxes) > 0:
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
                if y_res[0].keypoints is not None and len(y_res[0].keypoints.xy) > best_i:
                    best_kpts_xy = y_res[0].keypoints.xy[best_i].cpu().numpy()
                    if y_res[0].keypoints.conf is not None:
                        best_kpts_conf = y_res[0].keypoints.conf[best_i].cpu().numpy()

        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            roi_bgr = bgr[y0:y1, x0:x1]
        else:
            x0, y0, x1, y1 = 0, 0, vw, vh
            roi_bgr = bgr

        img_lm = None
        world_lm = None
        conf = 0.0

        if mp_pose is not None and roi_bgr.size > 0:
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            res = mp_pose.process(roi_rgb)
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

        if img_lm is None and best_kpts_xy is not None:
            img_lm, world_lm, conf = _coco17_to_mp33(best_kpts_xy, best_kpts_conf, vw, vh)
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
        "gpu": gpu_name,
        "durationSec": round(duration_sec, 3),
        "aspect": round(aspect, 4),
        "fps": round(len(frames_out) / max(0.5, duration_sec), 2),
        "totalFrames": len(frames_out),
        "detectedFrames": detected_count,
        "frames": frames_out,
    }


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    job_input = (event or {}).get("input") or {}
    device, gpu_name = _get_device_and_gpu()

    if job_input.get("ping") is True:
        yolo_pose, mp_pose, load_err = _ensure_fast_models()
        gvhmr_configured = bool(os.environ.get("SMPL_ZIP_URL", "").strip()) and bool(
            os.environ.get("SMPLX_ZIP_URL", "").strip()
        )
        return {
            "ok": yolo_pose is not None,
            "mode": "runpod-serverless",
            "gpu": gpu_name,
            "device": device,
            "mediapipeReady": mp_pose is not None,
            "gvhmrConfigured": gvhmr_configured,
            "gvhmrReady": _GVHMR_READY,
            "engine": (
                "Dual-Engine: GVHMR Pro (SMPL-X) + YOLOv8x-Pose"
                if gvhmr_configured
                else "YOLOv8x-Pose + Heavy-3D-GPU (RunPod)"
            ),
            "warning": load_err,
        }

    video_b64 = job_input.get("videoBase64")
    if not isinstance(video_b64, str) or len(video_b64) < 32:
        return {"ok": False, "error": "Missing videoBase64 input."}
    if len(video_b64) > 85_000_000:
        return {"ok": False, "error": "Video exceeds 60MB payload limit."}

    engine_mode = str(job_input.get("engineMode") or "auto").lower().strip()
    static_cam = bool(job_input.get("staticCam", True))
    target_fps = float(job_input.get("fps", 24))
    outline = job_input.get("subjectOutline")

    try:
        import cv2

        video_bytes = base64.b64decode(video_b64)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(video_bytes)
            tmp.flush()
            vpath = Path(tmp.name)

            cap = cv2.VideoCapture(str(vpath))
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if not math.isfinite(src_fps) or src_fps < 5 or src_fps > 120:
                src_fps = 30.0
            cap.release()

            gvhmr_warning: Optional[str] = None
            want_gvhmr = engine_mode in ("auto", "gvhmr", "both")
            has_smpl_env = bool(os.environ.get("SMPL_ZIP_URL", "").strip())

            if want_gvhmr and (has_smpl_env or engine_mode == "gvhmr"):
                ready, msg = _ensure_gvhmr_assets()
                if ready:
                    try:
                        out = _run_gvhmr_video(vpath, vw, vh, src_fps, static_cam=static_cam)
                        out["elapsedSec"] = round(time.time() - t0, 2)
                        return out
                    except Exception as g_err:
                        gvhmr_warning = f"GVHMR fallback to Fast GPU: {g_err}"
                        print(f"[Vestris GVHMR] {gvhmr_warning}")
                else:
                    gvhmr_warning = msg
                    print(f"[Vestris GVHMR] {msg}; falling back to Fast GPU.")

            out = _run_fast_gpu_video(vpath, target_fps=target_fps, outline=outline)
            out["elapsedSec"] = round(time.time() - t0, 2)
            if gvhmr_warning:
                out["gvhmrWarning"] = gvhmr_warning
            return out
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Worker error: {exc}",
            "trace": traceback.format_exc()[-500:],
        }


if __name__ == "__main__":
    print("[Vestris Dual-Engine RunPod Worker] Starting RunPod Serverless listener...")
    runpod.serverless.start({"handler": handler})
