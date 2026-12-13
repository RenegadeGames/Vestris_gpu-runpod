FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV GVHMR_DIR=/app/GVHMR

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget unzip \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --prefer-binary -r /app/requirements.txt

# chumpy (pure Python) + prebuilt pytorch3d wheel ONLY (never stall compiling C++ from source!)
RUN pip install --no-cache-dir --no-build-isolation chumpy || true
RUN pip install --no-cache-dir --only-binary=:all: pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt231/download.html \
    || pip install --no-cache-dir --only-binary=:all: pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html \
    || true

# Clone official ZJU3DV GVHMR repo (YOLOv8x + ViTPose-Huge + HMR2 + World-Grounded SMPL-X)
RUN git clone --depth 1 https://github.com/zju3dv/GVHMR.git /app/GVHMR \
    && pip install --no-cache-dir --no-deps -e /app/GVHMR || true

# Pre-download YOLOv8x-Pose weights & verify core imports at build time
RUN python -c "import runpod, cv2, mediapipe as mp, torch, gdown, smplx; from ultralytics import YOLO; assert hasattr(mp, 'solutions'), 'mediapipe.solutions missing'; YOLO('yolov8x-pose.pt'); print('[Vestris Fast Dual-Engine Build OK] torch=', torch.__version__, 'mp=', mp.__version__)"

COPY handler.py /app/handler.py

# Smoke-test handler.py import at build time so worker NEVER boots unhealthy
RUN python -c "import handler; assert callable(handler.handler); print('[Vestris Handler Import OK]')"

# CRITICAL: Clear any inherited base-image ENTRYPOINT so RunPod Serverless ALWAYS executes handler.py
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
