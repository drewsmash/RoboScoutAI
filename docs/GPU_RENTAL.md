# Rent a GPU for RoboScout Vision

Full match tracking (SAM 3 + multi-cam) wants ~24 GB+ VRAM. You don’t need to
own a card — Parallax’s CLI already rents one, ships the code, and tunnels the
UI back to your laptop.

## Who to rent from

| Provider | Best for | Key env var | Sign up |
| --- | --- | --- | --- |
| **[RunPod](https://www.runpod.io/)** | Default path; Secure cloud; swarm of pods for a whole event | `RUNPOD_API` | Console → Settings → API Keys |
| **[vast.ai](https://vast.ai/)** | Cheapest spot GPUs (e.g. RTX 5090 ~$0.75–1/h); pick a specific offer | `VASTAI_API` | Account → API key; also register your SSH public key |

Both are already wired in `parallax/deploy/runpod/runpod_cli.py`. Your rental
API keys **stay on your machine** — they are never copied to the rented box.

Other options (manual; no first-class CLI plugin yet): Lambda, Paperspace,
any Ubuntu + CUDA 12.8 box — use `parallax/deploy/runpod/bootstrap.sh` over SSH
(see Parallax README “Any other Linux GPU server”).

### What card to pick

| Goal | GPU class | Ballpark |
| --- | --- | --- |
| One match / event weekend | RTX 3090 / 4090 / 5090 (24 GB) | ~5–9 min/match |
| Comfortable headroom | A40 / L40S / A6000 (48 GB) | RunPod Secure ~$0.6–1.1/h |
| Fast + swarm | RTX 5090 on vast, or H100 on RunPod | $0.75–3+/h |

Pipeline is partly CPU-bound; more VRAM helps SAM 3, but a fast CPU on the
host matters too (`rp gpus` / `rp vast-offers` show stock).

## One-time setup

1. **Keys in `parallax/.env`** (never commit):

```bash
cp parallax/.env.example parallax/.env
# fill:
#   TBA_API_KEY=...
#   HF_TOKEN=...          # request access to facebook/sam3 first
#   JEV_TYPESAFE_API_TOKEN=...   # or use local reader
#   RUNPOD_API=...        # and/or
#   VASTAI_API=...
```

2. **SSH key** on the machine that runs the CLI (RunPod injects `PUBLIC_KEY`;
   vast.ai needs the same key registered in their account UI).

3. **Alias** from the Parallax tree:

```bash
cd parallax
alias rp='.venv/bin/python deploy/runpod/runpod_cli.py'
# or: python3 deploy/runpod/runpod_cli.py …
```

## Rent on RunPod

```bash
rp gpus                                    # live prices / VRAM / stock
rp up --dry-run --secrets-from-env         # preview only
rp up --gpu "NVIDIA GeForce RTX 4090" --yes --secrets-from-env
# first boot ~10–15 min (venv + SAM 3 download)

rp tunnel --reconnect                      # UI via SSH tunnel
# default tunnel target: http://localhost:8014  → pod :8004
# use a free local port from our allow-list if 8014 is taken, e.g.:
#   ssh -L 8200:localhost:8004 …
```

Then open the tunneled URL, load a TBA event, run matches.

```bash
rp status | rp logs -f | rp pull | rp stop | rp terminate
```

## Rent on vast.ai

```bash
rp vast-offers --gpu "RTX 5090" --max-dph 1.0   # pick an offer ID
rp up --provider vast --offer OFFER_ID --secrets-from-env
rp tunnel --reconnect
rp pull && rp terminate
```

## Whole event / live quals

```bash
rp swarm plan --name cur --event 2026cur --download
rp swarm up --name cur --count 4
rp swarm run --name cur --terminate-when-done
rp swarm import --name cur --apply
```

Live mode polls TBA, downloads at home (YouTube blocks datacenter IPs), and
farms matches to idle pods — see `parallax/deploy/runpod/README.md`.

## From RoboScoutAI

- Settings → **Rent GPU** summarizes providers + whether `RUNPOD_API` /
  `VASTAI_API` are present (never shows the secret).
- `GET /api/gpu/rental` returns the same checklist as JSON.
- Actual rent/terminate stays on the CLI so billing keys never hit the web app.

After a rented job finishes, `POST /api/parallax/import` can pull scouting JSON
into the Scoutbook.
