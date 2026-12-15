# RoboScout Vision — Parallax engine (GPU optional; CPU falls back to Kalman)
# Full CUDA/SAM3 stack: follow README + deploy/runpod bootstrap on a GPU host.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FRC_PORT=8100 \
    TEAM_READER=local \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      tesseract-ocr \
      tesseract-ocr-eng \
      libgl1 \
      libglib2.0-0 \
      curl \
      git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Lightweight CPU deps for boot / UI / TBA. Install GPU torch+SAM separately on GPU nodes.
COPY deploy/runpod/requirements-runpod-overrides.txt /tmp/overrides.txt
RUN pip install --no-cache-dir \
      fastapi uvicorn[standard] python-multipart pydantic httpx \
      numpy opencv-python-headless==4.10.0.84 Pillow \
      python-dotenv yt-dlp pupil-apriltags \
      huggingface_hub requests

COPY . /app

RUN mkdir -p /app/web/uploads /app/data
VOLUME ["/app/web/uploads", "/app/data"]

EXPOSE 8100
CMD ["sh", "-c", "python web/app.py"]
