FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV GVHMR_DIR=/app/GVHMR

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget unzip \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Keep setuptools < 81 (preserves pkg_resources for chumpy/GVHMR) and packaging 24.2 (for lightning 2.4)
RUN pip install --no-cache-dir "pip==24.3.1" "setuptools==75.8.2" "wheel==0.45.1" "packaging==24.2"

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --prefer-binary -r /app/requirements.txt

# chumpy (pure Python) + prebuilt pytorch3d wheel ONLY (never stall compiling C++ from source)
RUN pip install --no-cache-dir --no-build-isolation chumpy || true
RUN pip install --no-cache-dir --only-binary=:all: pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt231/download.html \
    || pip install --no-cache-dir --only-binary=:all: pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html \
    || true

# Clone official ZJU3DV GVHMR repo (YOLOv8x + ViTPose-Huge + HMR2 + World-Grounded SMPL-X)
RUN git clone --depth 1 https://github.com/zju3dv/GVHMR.git /app/GVHMR \
    && pip install --no-cache-dir --no-deps -e /app/GVHMR || true

# Pre-download YOLOv8x-Pose weights & verify CUDA torch + core imports at build time
RUN python -c "import runpod, cv2, mediapipe as mp, torch, gdown, smplx; from ultralytics import YOLO; assert torch.version.cuda, 'CUDA torch overwritten'; assert hasattr(mp, 'solutions'), 'mediapipe.solutions missing'; YOLO('yolov8x-pose.pt'); print('[Vestris Fast Dual-Engine Build OK] torch=', torch.__version__, 'cuda=', torch.version.cuda, 'mp=', mp.__version__)"

COPY handler.py /app/handler.py

# Smoke-test handler.py import at build time so worker NEVER boots unhealthy
RUN python -c "import handler; assert callable(handler.handler); print('[Vestris Handler Import OK]')"

# CRITICAL: Clear any inherited base-image ENTRYPOINT so RunPod Serverless ALWAYS executes handler.py
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
