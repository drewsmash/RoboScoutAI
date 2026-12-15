#!/usr/bin/env bash
# Deploy the committed showcase site to Railway with `railway up`, uploading only
# showcase/ (well under 1 MB plus the frontend's assets), not the whole repo.
#
#   bash showcase/deploy_railway.sh [service]        # service defaults to "showcase"
#
# Run from anywhere inside the repo. It deploys what is COMMITTED at HEAD (git
# archive), so commit first. The first run links the staging dir to a project:
# set RAILWAY_PROJECT_ID (and optionally RAILWAY_ENVIRONMENT, default
# "production") or answer `railway link`'s prompt.
#
# Why a staging dir: `railway up` applies ignore files with gitignore semantics,
# so a repo-root .dockerignore whitelist ("*" then "!dir/") cannot re-include
# nested paths and Railway would fall back to its auto-builder; uploading from
# the repo root would also send gigabytes of untracked data. A root Dockerfile
# is the only build config `railway up` reliably honours, so the staged copy
# gets showcase/Dockerfile and showcase/railway.json at its root.
#
# The site's data is NOT deployed with the code: scripts/publish_showcase.py
# writes it to the bucket the service reads (AWS_S3_BUCKET_NAME etc. set on the
# service, e.g. as references to a Railway bucket's variables).
set -euo pipefail
SERVICE=${1:-showcase}
REPO=$(git rev-parse --show-toplevel)
STAGE=$(mktemp -d -t showcase-deploy.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT

git -C "$REPO" archive HEAD showcase | tar -x -C "$STAGE"
cp "$STAGE/showcase/Dockerfile" "$STAGE/Dockerfile"
python3 - "$STAGE" <<'PY'
import json, sys
p = f"{sys.argv[1]}/showcase/railway.json"
d = json.load(open(p))
d["build"]["dockerfilePath"] = "Dockerfile"
d["build"].pop("watchPatterns", None)
json.dump(d, open(f"{sys.argv[1]}/railway.json", "w"), indent=2)
PY

cd "$STAGE"
if [ -n "${RAILWAY_PROJECT_ID:-}" ]; then
  railway link --project "$RAILWAY_PROJECT_ID" --environment "${RAILWAY_ENVIRONMENT:-production}" >/dev/null
else
  railway link
fi
railway service link "$SERVICE" >/dev/null
echo "uploading $(du -sh . | cut -f1) from $(git -C "$REPO" rev-parse --short HEAD) to service $SERVICE"
railway up --service "$SERVICE" --detach -m "showcase $(git -C "$REPO" rev-parse --short HEAD)"
