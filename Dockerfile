FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download YOLOv8x-Pose weights and verify all imports at build time
RUN python3 -c "import runpod, cv2, mediapipe as mp, torch; from ultralytics import YOLO; assert hasattr(mp, 'solutions'), 'mediapipe.solutions missing'; YOLO('yolov8x-pose.pt'); print('[Vestris Build OK] mediapipe=', mp.__version__, 'torch=', torch.__version__)"

COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
