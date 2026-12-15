# Parallax showcase site

The public, read-only site for Parallax (parallax.team2102.org). It shows events
we have processed: match replays with a live field map, team pages (stats,
robot photos, highlight clips, what the tracking says about the robot, change
across events), leader boards. It does **no processing**: there is no upload, no login, no write
endpoint. A publish script on the machine that has the replays builds JSON
bundles and web-sized replay videos and writes them to object storage; the
server only reads that storage.

```
scripts/publish_showcase.py  --(JSON + mp4)-->  storage  <--(read)--  showcase/app.py  --> browser
   (local .venv, web.scouting)             S3 bucket / data/showcase/      (Railway)
```

* `DATA.md`: the data contract (storage keys, URLs, every JSON shape, video/field sync).
* `app.py`: FastAPI server. `GET /data/<path>` (JSON + field image, cached, ETag,
  gzip), `GET /media/<path>` (local: file with Range; S3: 302 to a presigned URL),
  `GET /static/...`, `GET /download/events/<event>.json` (whole event as one JSON
  attachment) and `GET /download/events/<event>/matches/<match_key>.json`,
  everything else = `static/index.html` (single-page app).
* `storage.py` / `config.py`: local-folder and S3 backends.
* `static/`: the frontend.

## Run locally

```bash
.venv/bin/python scripts/publish_showcase.py 2026cur --dest local --videos qm8,f1m1
.venv/bin/python -m uvicorn showcase.app:app --port 8090      # or: python -m showcase.app
# http://localhost:8090/
```

Local data lives in `data/showcase/` (git-ignored); transcodes are cached in
`data/showcase_cache/` (git-ignored).

## Publish

```bash
.venv/bin/python scripts/publish_showcase.py 2026cur                      # JSON only
.venv/bin/python scripts/publish_showcase.py 2026cur --videos qm8,f1m1    # + those replays
.venv/bin/python scripts/publish_showcase.py 2026cur --videos all         # every replay (~25-30 MB each at 720p)
.venv/bin/python scripts/publish_showcase.py 2026cur --dry-run            # build, write nothing
.venv/bin/python scripts/publish_showcase.py --reel-youtube ZpAQoMeAiNk   # the reel shown on the home page
.venv/bin/python scripts/publish_showcase.py --home-match 2026cur_f1m1   # pin the match the home page plays ('' clears)
.venv/bin/python scripts/publish_showcase.py 2026cur --teams-only          # team photos, highlight clips, facts
.venv/bin/python scripts/publish_showcase.py --list
.venv/bin/python scripts/publish_showcase.py --unpublish 2026cur --yes
```

* Only the events named are written; `index.json` keeps every other event.
* Unchanged files are skipped, so re-publishing after a re-run of a few matches
  only uploads what changed.
* Videos are always the latest HUD render. A HUD is stale when its replay's
  `draw.jsonl.gz`, `meta.json`, `floor_fuel.json(.gz)`, slot corrections or the
  HUD code (`web/hud_render.py`, `hud_draw.py`, `hud_labels.py`, last commit
  time) are newer than its `render.json` `rendered_at`; the publisher then
  re-renders it in-process (CPU, about a minute each, like
  `scripts/render_replays.py`) before transcoding. Don't run it while a GPU
  analysis job is going.
* `--videos all|none|since:YYYY-MM-DD|qm8,f1m1` picks the videos to publish
  (`since:` = matches whose replay was created on or after that date).
* A match that already has a published video but is not in `--videos` is left
  alone while its video is current, and refreshed (re-render if stale,
  re-transcode, re-upload) when it is not, so after any normal publish every
  video on the site is current.
* `--no-rerender` never renders: a new stale video is not published (warning),
  and an out-of-date published video is kept with a WARNING naming why and the
  command that refreshes it; its reference is dropped only when the match was
  re-analysed (new replay) or its mp4 is gone.
* `--prune-videos` deletes published videos of the named events that are not
  in `--videos` (`--videos none --prune-videos` removes them all); `--dry-run`
  lists what would go.
* The summary ends with `videos: N fresh, N re-rendered, N kept-stale, N dropped,
  N pruned`; a failed render publishes that match without video and the script
  exits 1.
* `--teams-only` builds each team's robot photos (two to five, one per camera
  view), its three most notable highlight clips and its facts
  (`scripts/showcase_teams.py`) for events that are already published. It reads
  the published event, team and match files plus the local replays and source
  videos, and writes team files and `media/<event>/teams/` only: no match file,
  HUD video or render. CPU only, a few minutes per event (`--workers N` clips at
  a time, `--only-teams 254,2102` for a few teams, `--dry-run` lists the picks).
  Photos and clips are cached under `data/showcase_cache/teams/`. Photos with a
  person standing in front of the robot are skipped when the stock COCO weights
  `yolov8m.pt` are at the repo root (ultralytics fetches them on first use of
  `YOLO("yolov8m.pt")`); without the file the run says so and skips that check.
* A full publish keeps the photos and clips each team file already has and
  rewrites the facts; add `--team-media` to rebuild the media in the same run.
  `--prune-videos` never touches team media.
* Every run rewrites `site/teams/<team>.json` (one team across all published
  events, which the team page's "Across events" section reads).
* `--dest local|s3` (default: s3 when a bucket is configured, else local).
* Partner-simulator events (`2026manta*`, `2026sonar*`) are refused unless
  `--allow-partner-sim`: they come from a partner team's private simulator.
* S3 publishing needs boto3 in the repo venv (`.venv/bin/pip install boto3`).

## Environment

| Variable | Used by | Meaning |
|---|---|---|
| `AWS_S3_BUCKET_NAME` (or `S3_BUCKET`) | both | bucket; empty = local folder |
| `AWS_ENDPOINT_URL` (or `S3_ENDPOINT`) | both | S3 endpoint (Railway bucket / Tigris: `https://t3.storage.dev`) |
| `AWS_DEFAULT_REGION` | both | default `auto` |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | both | bucket credentials (the server needs read; the publisher needs write) |
| `S3_URL_STYLE` | both | `virtual` (default) or `path` |
| `SHOWCASE_DATA_DIR` | both | local storage root (default `data/showcase`) |
| `PRESIGN_TTL_S` | server | presigned media URL lifetime (default 21600 = 6 h; re-signed after half) |
| `DATA_CACHE_TTL_S`, `DATA_CACHE_MAX_MB` | server | `/data` memory cache (default 60 s, 64 MB) |
| `PORT` | server | default 8090 locally, 8080 in the image |
| `TBA_API_KEY` | publisher | event name/city/dates when the app DB does not have them |

The publisher reads the repo `.env` (never overriding the real environment) and
never prints secrets.

The page's Content-Security-Policy allows `'self'`, media and images from the
bucket host, YouTube embeds from `https://www.youtube-nocookie.com` and
thumbnails from `https://i.ytimg.com`. Inline `<script>` is blocked; inline
styles are allowed.

Bucket CORS: videos are played from presigned URLs with a plain `<video src>`,
which needs no CORS. If the frontend ever `fetch()`es media (or draws video
frames to a canvas), the bucket needs a CORS rule allowing GET from the site
origin.

## Deploy (Railway)

```bash
bash showcase/deploy_railway.sh            # service "showcase"; deploys COMMITTED HEAD
```

It stages `git archive HEAD showcase` in a temp dir (with the Dockerfile and
railway.json at its root) and runs `railway up` from there; see the script's
comments for why. On the service set the bucket variables above (references to
the Railway bucket's variables work) and attach the custom domain. The image is
`python:3.12-slim` + fastapi/uvicorn/boto3 only; it never imports `web.*`,
torch or OpenCV.

## Tests

```bash
.venv/bin/python -m pytest tests/test_showcase_*.py -q
```
