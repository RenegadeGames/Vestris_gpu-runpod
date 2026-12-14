FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV BLENDER_VERSION=4.3.2
ENV BLENDER_BIN=/usr/local/blender/blender

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip curl xz-utils ffmpeg \
    libx11-6 libxi6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libglu1-mesa libsm6 libice6 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://download.blender.org/release/Blender4.3/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    -o /tmp/blender.tar.xz \
    && mkdir -p /usr/local/blender \
    && tar -xf /tmp/blender.tar.xz -C /usr/local/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz

RUN pip3 install --no-cache-dir runpod>=1.7.0

WORKDIR /app
COPY render/handler.py /app/handler.py
COPY render/render_vestris.py /app/render_vestris.py

CMD ["python3", "-u", "/app/handler.py"]
