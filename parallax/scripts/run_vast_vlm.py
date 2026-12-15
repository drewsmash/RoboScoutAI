#!/usr/bin/env python3
"""End-to-end Vast.ai runner for VLM teacher pseudo-labeling (vLLM + Qwen3-VL-32B).

Rents an 80GB A100/H100 (or uses --instance), uploads vlm_strips.tar +
vast_vlm_labeler.py, runs batched offline vLLM inference, downloads
vlm_labels.json + cal_report.json, and ALWAYS destroys the instance in finally.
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


def _hf_token() -> str:
    env = REPO / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if line.strip().startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _create_instance(max_dph: float = 1.65) -> tuple[int, float]:
    raw = subprocess.check_output([
        "vastai", "search", "offers",
        f"gpu_name in [A100_SXM4,A100_PCIE,H100_SXM,H100_PCIE,H200] gpu_ram>=75 num_gpus=1 "
        f"verified=true direct_port_count>=1 rentable=true reliability>0.98 disk_space>=150 "
        f"cuda_max_good>=12.8 inet_down>=1500 dph_total<={max_dph}",
        "-o", "dph_total", "--limit", "8", "--raw",
    ], text=True)
    offers = json.loads(raw)
    if not offers:
        raise RuntimeError(f"No 80GB A100/H100 offers found <= ${max_dph}/hr")
    for off in offers:
        oid = off["id"]
        dph = float(off["dph_total"])
        gname = off.get("gpu_name", "GPU")
        loc = off.get("geolocation", "")
        print(f"Trying offer {oid}: {gname} {loc} cuda={off.get('cuda_max_good')} ${dph:.3f}/hr...", flush=True)
        p = subprocess.run([
            "vastai", "create", "instance", str(oid),
            "--image", "vastai/pytorch:@vastai-automatic-tag",
            "--disk", "130", "--ssh", "--direct",
            "--label", "fuel-vlm-teacher", "--cancel-unavail", "--raw",
        ], capture_output=True, text=True)
        if p.returncode == 0:
            resp = json.loads(p.stdout)
            if resp.get("success"):
                cid = int(resp["new_contract"])
                print(f"CREATED_VLM_INSTANCE: {cid} ({gname} ${dph:.3f}/hr)", flush=True)
                return cid, dph
        print("  create failed:", p.stdout[:200], p.stderr[:200], flush=True)
    raise RuntimeError("Could not provision any 80GB VLM instance")


def _wait_running(inst_id: int, timeout_s: int = 420) -> tuple[str, int]:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=str(REPO / "data/eval/fuel_launch/vlm_pool/vlm_strips.tar"))
    ap.add_argument("--out-dir", default=str(REPO / "data/eval/fuel_launch/vlm_pool"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-dph", type=float, default=1.65)
    ap.add_argument("--instance", type=int, default=0)
    args = ap.parse_args()

    t_start = time.time()
    inst_id = args.instance
    dph = 0.0
    if not inst_id:
        inst_id, dph = _create_instance(max_dph=args.max_dph)

    try:
        host, port = _wait_running(inst_id)
        print(f"[{inst_id}] Uploading vlm_strips.tar + labeler...", flush=True)
        subprocess.run(["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", "mkdir -p /workspace/vlm_out"], check=True)
        subprocess.run(
            ["scp", *SSH_OPTS, "-P", str(port), args.tar, str(REPO / "scripts/vast_vlm_labeler.py"),
             f"root@{host}:/workspace/"],
            check=True,
        )
        hf_tok = _hf_token()
        # Write HF token to a temp env file on remote so it doesn't appear in command echo
        if hf_tok:
            subprocess.run(
                ["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", "cat > /workspace/.hf_env"],
                input=f"export HF_TOKEN={hf_tok}\nexport HF_HOME=/workspace/hf_cache\n",
                text=True, check=True,
            )
        else:
            subprocess.run(
                ["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}",
                 "echo 'export HF_HOME=/workspace/hf_cache' > /workspace/.hf_env"],
                check=True,
            )

        cmd = (
            "set -e; "
            "source /workspace/.hf_env; "
            "PY=$(for c in /venv/main/bin/python /opt/conda/bin/python /usr/local/bin/python3 $(which python3); do "
            "  [ -x \"$c\" ] && \"$c\" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null && { echo \"$c\"; break; }; "
            "done); "
            "echo \"Using PY=$PY\"; test -n \"$PY\"; "
            "\"$PY\" -m pip install -q --upgrade 'transformers>=4.57.0' accelerate pillow qwen-vl-utils; "
            "\"$PY\" -c 'import torch; assert torch.cuda.is_available()'; "
            f"\"$PY\" -u /workspace/vast_vlm_labeler.py "
            f"--tar /workspace/{Path(args.tar).name} "
            f"--out /workspace/vlm_out "
            f"--model {args.model} --batch-size {args.batch_size}"
        )
        print(f"[{inst_id}] Running vLLM teacher ({args.model})...", flush=True)
        subprocess.run(["ssh", *SSH_OPTS, "-p", str(port), f"root@{host}", cmd], check=True)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{inst_id}] Downloading vlm_labels.json + cal_report.json...", flush=True)
        subprocess.run(
            ["scp", *SSH_OPTS, "-P", str(port),
             f"root@{host}:/workspace/vlm_out/vlm_labels.json",
             f"root@{host}:/workspace/vlm_out/cal_report.json",
             str(out_dir) + "/"],
            check=True,
        )
        mins = (time.time() - t_start) / 60.0
        print(f"[{inst_id}] SUCCESS in {mins:.1f} min (est cost ${mins/60.0*dph:.2f})", flush=True)
    finally:
        print(f"[{inst_id}] Destroying Vast.ai instance to stop billing...", flush=True)
        subprocess.run(["vastai", "destroy", "instance", str(inst_id), "-y"], check=False)


if __name__ == "__main__":
    main()
