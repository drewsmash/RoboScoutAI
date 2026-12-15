# Docker dev stack (RoboScoutAI + Vision)

You run services in Docker and pick **free host ports**. Nothing is hard-coded.

## 1. Set ports

Defaults (from this host’s free-port allow-list):

| Service | Port |
| --- | --- |
| RoboScoutAI | **8600** |
| RoboScout Vision | **8100** |

```bash
cp .env.docker.example .env.docker
# defaults are already 8600 / 8100 — change only if those are taken
```

Other free ranges on this machine: `8600–8699`, `8100`/`8200`/`8700`/`8800`/`8888`, `8001–8010`, `8081–8089`, `3001–3010`, `5000–5010`, `9000`, `9090`.

Optional keys in the same file (or `parallax/.env`):

| Var | Purpose |
| --- | --- |
| `TBA_API_KEY` | Event schedules / videos |
| `HF_TOKEN` | SAM 3 (gated); without it, Kalman fallback |
| `JEV_TYPESAFE_API_TOKEN` | Hosted bumper reads |
| `TEAM_READER` | Default `local` (our preference) |

```bash
cp parallax/.env.example parallax/.env   # if you want keys file-local
```

## 2. Up

```bash
docker compose --env-file .env.docker up --build
```

| Service | Container | URL |
| --- | --- | --- |
| RoboScoutAI | `roboscout-app` | `http://localhost:$ROBOSCOUT_PORT/` (landing → sign-in → `/app`) |
| RoboScout Vision | `roboscout-vision` | `http://localhost:$PARALLAX_PORT/` |

Single-match analysis stays on RoboScoutAI. Event-scale multi-cam tracking is Vision.

## 2b. Website auth (default on in Docker)

Docker sets `ROBOSCOUT_AUTH_MODE=on`. Desktop / `uvicorn` from source keeps auth **off** so the studio stays at `/`.

| Var | Purpose |
| --- | --- |
| `ROBOSCOUT_AUTH_MODE` | `on` for website gate; `off` for local desktop |
| `ROBOSCOUT_SESSION_SECRET` | Signed cookie secret (set a long random value in prod) |
| `ROBOSCOUT_ADMIN_EMAIL` / `ROBOSCOUT_ADMIN_PASSWORD` | First admin (bootstrapped when users DB is empty) |
| `ROBOSCOUT_ADMIN_NAME` | Display name for that admin |
| `ROBOSCOUT_ALLOW_REGISTER` | `1` = open registration |
| `ROBOSCOUT_INVITE_CODE` | Optional shared invite (required on register when set and open register is off) |

Flow: `/` landing → `/login` → `/app` studio. APIs return `401` until signed in. Passwords are PBKDF2-SHA256 in `auth_users.json` under the data volume.

## 3. GPU (optional)

Uncomment the `deploy.resources` NVIDIA block under `vision` in `docker-compose.yml` when the host has `nvidia-container-toolkit`. For the full CUDA + SAM 3 pin set, use `parallax/deploy/runpod/bootstrap.sh` on a GPU box instead of the slim CPU image.

## 4. Scoutbook import

After Vision finishes an event metric / export, POST the JSON into RoboScoutAI:

```bash
curl -s -X POST "http://localhost:$ROBOSCOUT_PORT/api/parallax/import" \
  -H 'content-type: application/json' \
  -d '{"replace_event": true, "payload": '"$(cat export.json)"'}'
```

Cards land in the Scoutbook (`source: roboscout_vision`) for Pick List / Teams / Sheets.

## 5. Volumes

- `roboscout-data` → jobs + scout book  
- `vision-uploads` / `vision-data` → Parallax uploads + DB  

Source mounts keep UI/Python edits live without rebuild for most changes.
