#!/usr/bin/env python3
"""End-to-end Vast.ai runner for YOLO26s fuel_ball training.

Waits for instance to boot, uploads dataset + trainer via SSH/SCP, trains
yolo26s.pt on the remote GPU, downloads best.pt + val_metrics.json, and ALWAYS
destroys the Vast.ai instance in a finally block so billing stops immediately.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
]


def _wait_running(inst_id: int, timeout_s: int = 360) -> tuple[str, int]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        info = json.loads(subprocess.check_output(["vastai", "show", "instance", str(inst_id), "--raw"], text=True))
        st = info.get("actual_status")
        if st in ("exited", "offline", "unknown"):
            raise RuntimeError(f"Instance {inst_id} entered bad state: {st}")
        if st == "running":
            url = subprocess.check_output(["vastai", "ssh-url", str(inst_id)], text=True).strip()
            m = re.match(r"ssh://([^@]+)@([^:]+):(\d+)", url)
            if m:
                host, port = m.group(2), int(m.group(3))
                # Verify SSH is actually accepting connections
                probe = subprocess.run(
                    ["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", "echo ready"],
                    capture_output=True, text=True,
                )
                if probe.returncode == 0 and "ready" in probe.stdout:
                    print(f"[{inst_id}] SSH ready at root@{host}:{port} ({time.time()-t0:.0f}s)", flush=True)
                    return host, port
        print(f"[{inst_id}] waiting... status={st} ({time.time()-t0:.0f}s)", flush=True)
        time.sleep(10)
    raise TimeoutError(f"Instance {inst_id} did not become SSH-ready within {timeout_s}s")


def _create_4090() -> tuple[int, float]:
    raw = subprocess.check_output([
        "vastai", "search", "offers",
        "gpu_name in [RTX_4090,RTX_5090] num_gpus=1 verified=true direct_port_count>=1 "
        "rentable=true reliability>0.99 cuda_max_good>=12.8 disk_space>=50 inet_down>=500 "
        "geolocation=US dph_total<=0.60",
        "-o", "dph_total", "--limit", "8", "--raw",
    ], text=True)
    offers = json.loads(raw)
    if not offers:
        raw = subprocess.check_output([
            "vastai", "search", "offers",
            "gpu_name in [RTX_4090,RTX_5090] num_gpus=1 verified=true direct_port_count>=1 "
            "rentable=true reliability>0.99 cuda_max_good>=12.8 disk_space>=50 inet_down>=500 dph_total<=0.60",
            "-o", "dph_total", "--limit", "8", "--raw",
        ], text=True)
        offers = json.loads(raw)
    if not offers:
        raise RuntimeError("No RTX 4090/5090 offers found with cuda>=12.8")
    for off in offers:
        oid = off["id"]
        dph = float(off["dph_total"])
        gname = off.get("gpu_name", "RTX_4090")
        loc = off.get("geolocation", "")
        print(f"Trying offer {oid}: {gname} {loc} cuda={off.get('cuda_max_good')} ${dph:.3f}/hr...", flush=True)
        p = subprocess.run([
            "vastai", "create", "instance", str(oid),
            "--image", "vastai/pytorch:@vastai-automatic-tag",
            "--disk", "40", "--ssh", "--direct",
            "--label", "fuel-yolo26s", "--cancel-unavail", "--raw",
        ], capture_output=True, text=True)
        if p.returncode == 0:
            resp = json.loads(p.stdout)
            if resp.get("success"):
                cid = int(resp["new_contract"])
                print(f"CREATED_YOLO_INSTANCE: {cid} ({gname} ${dph:.3f}/hr)", flush=True)
                return cid, dph
        print("  create failed:", p.stdout[:180], p.stderr[:180], flush=True)
    raise RuntimeError("Could not create RTX 4090/5090 instance")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--tar", default=str(REPO / "data/eval/fuel_yolo/fuel_yolo_dataset.tar.gz"))
    ap.add_argument("--out-weights", default=str(REPO / "models/fuel_yolo26s.pt"))
    ap.add_argument("--out-metrics", default=str(REPO / "data/eval/fuel_yolo/val_metrics.json"))
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    t_start = time.time()
    inst_id = args.instance
    dph = 0.0
    if not inst_id:
        inst_id, dph = _create_4090()
    try:
        host, port = _wait_running(inst_id)
        print(f"[{inst_id}] Uploading dataset + trainer...", flush=True)
        subprocess.run(["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", "mkdir -p /workspace/fuel_yolo"], check=True)
        subprocess.run(
            ["scp", *SSH_OPTS, "-P", str(port), args.tar, str(REPO / "scripts/vast_yolo_train.py"),
             f"root@{host}:/workspace/"],
            check=True,
        )
        print(f"[{inst_id}] Locating CUDA Python & launching YOLO26s training...", flush=True)
        cmd = (
            "set -e; "
            "PY=$(for c in /venv/main/bin/python /opt/conda/bin/python /usr/local/bin/python3 $(which python3); do "
            "  [ -x \"$c\" ] && \"$c\" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null && { echo \"$c\"; break; }; "
            "done); "
            "echo \"Using PY=$PY\"; test -n \"$PY\"; "
            "\"$PY\" -c 'import ultralytics' 2>/dev/null || \"$PY\" -m pip install -q ultralytics; "
            f"\"$PY\" -u /workspace/vast_yolo_train.py "
            f"--tar /workspace/{Path(args.tar).name} "
            f"--work /workspace/fuel_yolo "
            f"--epochs {args.epochs} --imgsz {args.imgsz} --batch {args.batch}"
        )
        subprocess.run(["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", cmd], check=True)

        Path(args.out_weights).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)
        print(f"[{inst_id}] Downloading trained weights & metrics...", flush=True)
        subprocess.run(
            ["scp", *SSH_OPTS, "-P", str(port),
             f"root@{host}:/workspace/fuel_yolo/runs/fuel_yolo26s/weights/best.pt", args.out_weights],
            check=True,
        )
        subprocess.run(
            ["scp", *SSH_OPTS, "-P", str(port),
             f"root@{host}:/workspace/fuel_yolo/val_metrics.json", args.out_metrics],
            check=True,
        )
        mins = (time.time() - t_start) / 60.0
        print(f"[{inst_id}] SUCCESS in {mins:.1f} min (est cost ${mins/60.0*dph:.2f}) -> {args.out_weights}", flush=True)
    finally:
        print(f"[{inst_id}] Destroying Vast.ai instance to stop billing...", flush=True)
        subprocess.run(["vastai", "destroy", "instance", str(inst_id), "-y"], check=False)


if __name__ == "__main__":
    main()
