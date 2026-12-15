# Parallax showcase site: read-only server over published bundles (showcase/DATA.md).
# Build context = REPO ROOT, and only showcase/ is copied:
#   docker build -f showcase/Dockerfile -t parallax-showcase .
# (showcase/deploy_railway.sh stages `git archive HEAD showcase` and builds that.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080

WORKDIR /app
COPY showcase/requirements.txt showcase/requirements.txt
RUN pip install -r showcase/requirements.txt

COPY showcase showcase
RUN python -c "import showcase.storage, showcase.config, fastapi, boto3"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/healthz', timeout=4)" || exit 1
# One worker is plenty: /data is served from an in-memory cache and /media is a
# redirect to the bucket, so the process does almost no work per request.
CMD ["sh", "-c", "uvicorn showcase.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
