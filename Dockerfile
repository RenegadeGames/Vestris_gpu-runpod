FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download YOLOv8x-Pose weights into the image for fast RunPod FlashBoot cold starts
RUN python3 -c "from ultralytics import YOLO; YOLO('yolov8x-pose.pt')"

COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
