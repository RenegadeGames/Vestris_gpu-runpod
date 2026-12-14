"""
Vestris Cloud Cinema Render Worker — RunPod Serverless RTX 4090 (Blender 4.3+ Cycles OptiX)
==========================================================================================
Runs the exact same Principled PBR .GLB + Multi-Pass (AOV) Blender Cycles OptiX / EEVEE Next
pipeline in the cloud ($0 when idle, pennies per render).
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict

import runpod  # type: ignore

BLENDER_BIN = os.environ.get("BLENDER_BIN", shutil.which("blender") or "/usr/local/blender/blender")
RENDER_SCRIPT_PATH = Path("/app/render_vestris.py")


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    payload = event.get("input") or {}
    job_spec = payload.get("jobSpec") or {}
    scene_glb_b64 = payload.get("sceneGlbBase64")

    with tempfile.TemporaryDirectory(prefix="vestris_cloud_render_") as tmp:
        tmp_dir = Path(tmp)
        spec_path = tmp_dir / "job_spec.json"
        glb_path = tmp_dir / "scene.glb"
        out_dir = tmp_dir / "out"
        out_dir.mkdir(exist_ok=True)

        spec_path.write_text(json.dumps(job_spec), encoding="utf-8")
        if isinstance(scene_glb_b64, str) and len(scene_glb_b64) > 32:
            glb_path.write_bytes(base64.b64decode(scene_glb_b64))

        cmd = [
            BLENDER_BIN,
            "--background",
            "--factory-startup",
            "--python",
            str(RENDER_SCRIPT_PATH),
            "--",
            str(spec_path),
            str(glb_path),
            str(out_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": f"Blender Cycles OptiX exited with code {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}",
            }

        result: Dict[str, Any] = {"ok": True}
        mp4_files = list(out_dir.glob("*.mp4"))
        if mp4_files:
            result["mp4Base64"] = base64.b64encode(mp4_files[0].read_bytes()).decode("ascii")

        exr_dir = out_dir / "exr_passes"
        if exr_dir.exists() and any(exr_dir.iterdir()):
            zip_path = out_dir / "vestris_aov_exr.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for fpath in sorted(exr_dir.rglob("*")):
                    if fpath.is_file():
                        zf.write(fpath, arcname=fpath.relative_to(exr_dir))
            result["exrZipBase64"] = base64.b64encode(zip_path.read_bytes()).decode("ascii")

        return result


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
