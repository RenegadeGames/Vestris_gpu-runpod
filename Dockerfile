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

# chumpy (pure Python) + exact prebuilt pytorch3d wheel for Python 3.10 + CUDA 12.1 + PyTorch 2.3.1
RUN pip install --no-cache-dir --no-build-isolation chumpy
RUN pip install --no-cache-dir --only-binary=:all: pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt231/download.html

# Clone and install official ZJU3DV GVHMR (YOLOv8x + ViTPose-Huge + 4D-Humans HMR2 + World-Grounded SMPL-X)
RUN git clone --depth 1 https://github.com/zju3dv/GVHMR.git /app/GVHMR \
    && pip install --no-cache-dir --no-deps -e /app/GVHMR

# Clone Meta SAM 3D Body + Momentum Human Rig (MHR — Apache 2.0 / SAM Commercial-Safe)
ENV SAM3D_DIR=/app/sam-3d-body
RUN pip install --no-cache-dir --prefer-binary roma dill pyrootutils appdirs jsonlines optree braceexpand \
    && git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /app/sam-3d-body \
    && pip install --no-cache-dir --no-deps -e /app/sam-3d-body || true

# Hard build-time verification that EVERY GVHMR + 4D-Humans + GPU Refit module & CUDA PyTorch import cleanly
RUN python -c "import runpod, cv2, scipy, torch, pytorch3d, smplx, gdown; from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL; from hmr4d.utils.preproc import Tracker, Extractor, VitPoseExtractor; from hmr4d.utils.smplx_utils import make_smplx; assert torch.version.cuda, 'CUDA torch overwritten'; print('[Vestris Dual-Engine GPU Build OK] torch=', torch.__version__, 'cuda=', torch.version.cuda)"

COPY handler.py /app/handler.py

# Smoke-test handler.py import at build time so worker NEVER boots unhealthy
RUN python -c "import handler; assert callable(handler.handler) and callable(handler._gpu_reprojection_and_floor_refit) and callable(handler._run_sam3d_mhr_pipeline); print('[Vestris RunPod Worker OK]', handler.WORKER_VERSION)"

# CRITICAL: Clear any inherited base-image ENTRYPOINT so RunPod Serverless ALWAYS executes handler.py
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
