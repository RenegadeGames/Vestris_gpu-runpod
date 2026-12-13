FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV GVHMR_DIR=/app/GVHMR

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget unzip build-essential cmake \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# chumpy needs --no-build-isolation on modern pip; pytorch3d prebuilt wheel for Py3.10 + PyTorch 2.3 + CUDA 12.1
RUN pip install --no-cache-dir --no-build-isolation chumpy || true
RUN pip install --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt231/download.html \
    || pip install --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html \
    || true

# Clone official ZJU3DV GVHMR repo (YOLOv8x + ViTPose-Huge + HMR2 + World-Grounded SMPL-X)
RUN git clone --depth 1 https://github.com/zju3dv/GVHMR.git /app/GVHMR \
    && pip install --no-cache-dir --no-deps -e /app/GVHMR || true

# Pre-download YOLOv8x-Pose weights & verify core RunPod + MediaPipe imports at build time
RUN python -c "import runpod, cv2, mediapipe as mp, torch, gdown, smplx; from ultralytics import YOLO; assert hasattr(mp, 'solutions'), 'mediapipe.solutions missing'; YOLO('yolov8x-pose.pt'); print('[Vestris Dual-Engine Build OK] torch=', torch.__version__, 'mp=', mp.__version__)"

COPY handler.py /app/handler.py

# CRITICAL: Clear any inherited base-image ENTRYPOINT so RunPod Serverless ALWAYS executes handler.py
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
