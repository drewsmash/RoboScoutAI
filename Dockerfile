# RoboScoutAI — single-match VOD analysis (CPU-friendly)
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROBOSCOUT_HOST=0.0.0.0 \
    ROBOSCOUT_PORT=8765

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libgl1 \
      libglib2.0-0 \
      curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-parallax.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-parallax.txt || true

COPY app.py ./
COPY ramscout ./ramscout
COPY web ./web
COPY scripts ./scripts
COPY docs ./docs
COPY NOTICE LICENSE* ./

# Writable job / scout data (compose mounts a volume here)
RUN mkdir -p /app/data/jobs
VOLUME ["/app/data"]

EXPOSE 8765
CMD ["sh", "-c", "uvicorn app:app --host ${ROBOSCOUT_HOST:-0.0.0.0} --port ${ROBOSCOUT_PORT:-8765}"]
