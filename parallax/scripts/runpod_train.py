#!/usr/bin/env python3
"""Minimal RunPod pod lifecycle manager for standalone training jobs (GraphQL API).

Uses https://api.runpod.io/graphql via deploy/runpod/runpod_cli.py auth & SSH helpers,
keeping training-pod state isolated in deploy/runpod/.train_pods.json.

Usage:
    .venv/bin/python scripts/runpod_train.py up --tag calib_kp --gpu "NVIDIA L40S,NVIDIA RTX 6000 Ada Generation" --cloud COMMUNITY
    .venv/bin/python scripts/runpod_train.py status
    .venv/bin/python scripts/runpod_train.py ssh --tag calib_kp -- "nvidia-smi"
    .venv/bin/python scripts/runpod_train.py rsync --tag calib_kp local/ POD:/workspace/remote/
    .venv/bin/python scripts/runpod_train.py terminate --tag calib_kp
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "deploy" / "runpod"))
import runpod_cli as rc  # noqa: E402

TRAIN_STATE = REPO / "deploy" / "runpod" / ".train_pods.json"


def load_all() -> dict:
    return json.loads(TRAIN_STATE.read_text()) if TRAIN_STATE.exists() else {}


def save_all(d: dict) -> None:
    TRAIN_STATE.write_text(json.dumps(d, indent=2))


def gql_get_pod(pod_id: str) -> dict:
    q = f"""query {{
      pod(input: {{podId: {json.dumps(pod_id)}}}) {{
        id name desiredStatus costPerHr
        machine {{ gpuDisplayName }}
        runtime {{ ports {{ ip isIpPublic privatePort publicPort type }} }}
      }}
    }}"""
    return rc.graphql(q).get("pod") or {}


def gql_create_pod(*, name: str, gpu_id: str, cloud: str, image: str, volume_gb: int,
                   container_gb: int, pubkey: str, min_vcpu: int, min_ram: int) -> dict:
    q = f"""mutation {{
      podFindAndDeployOnDemand(input: {{
        cloudType: {cloud},
        gpuCount: 1,
        volumeInGb: {int(volume_gb)},
        containerDiskInGb: {int(container_gb)},
        minVcpuCount: {int(min_vcpu)},
        minMemoryInGb: {int(min_ram)},
        gpuTypeId: {json.dumps(gpu_id)},
        name: {json.dumps(name)},
        imageName: {json.dumps(image)},
        volumeMountPath: "/workspace",
        ports: "22/tcp",
        startSsh: true,
        supportPublicIp: true,
        env: [{{key: "PUBLIC_KEY", value: {json.dumps(pubkey.strip())}}}]
      }}) {{
        id name desiredStatus costPerHr
        machine {{ gpuDisplayName }}
      }}
    }}"""
    return rc.graphql(q).get("podFindAndDeployOnDemand") or {}


def gql_terminate_pod(pod_id: str) -> None:
    q = f"""mutation {{ podTerminate(input: {{podId: {json.dumps(pod_id)}}}) }}"""
    rc.graphql(q)


def refresh_st(st: dict) -> dict:
    pod = gql_get_pod(st["pod_id"])
    st["desired_status"] = pod.get("desiredStatus")
    st["cost_per_hr"] = pod.get("costPerHr")
    m = pod.get("machine") or {}
    if m.get("gpuDisplayName"):
        st["gpu"] = m["gpuDisplayName"]
    ports = ((pod.get("runtime") or {}).get("ports") or [])
    for p in ports:
        if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            st["ssh_host"] = p["ip"]
            st["ssh_port"] = int(p["publicPort"])
            break
    return pod


def wait_ssh(tag: str, st: dict, timeout_s: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        pod = refresh_st(st)
        d = load_all(); d[tag] = st; save_all(d)
        if st.get("ssh_host"):
            r = subprocess.run(rc.ssh_base(st) + ["echo ok"], capture_output=True, timeout=30)
            if r.returncode == 0 and b"ok" in r.stdout:
                print(f"ssh ready: root@{st['ssh_host']} -p {st['ssh_port']} ({time.time() - t0:.0f}s)", flush=True)
                return
        print(f"  waiting for pod/ssh... status={pod.get('desiredStatus')} ip={st.get('ssh_host') or '-'} ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(8)
    raise SystemExit("ssh not ready in time")


def cmd_up(a) -> None:
    all_st = load_all()
    if a.tag in all_st and all_st[a.tag].get("pod_id"):
        print(f"Tag {a.tag} already has pod {all_st[a.tag]['pod_id']}; refreshing...", flush=True)
        st = all_st[a.tag]
    else:
        pubkey_path = Path(str(rc.ssh_key_path()) + ".pub")
        if not pubkey_path.exists():
            raise SystemExit(f"SSH public key not found at {pubkey_path}")
        pubkey = pubkey_path.read_text().strip()
        gpus = [g.strip() for g in a.gpu.split(",") if g.strip()]
        clouds = [a.cloud.upper()] + (["SECURE"] if a.cloud.upper() == "COMMUNITY" and a.fallback_secure else [])
        pod = None
        last_err = None
        for cloud in clouds:
            for gpu_id in gpus:
                try:
                    print(f"Trying RunPod {cloud} {gpu_id} (vol={a.volume}G)...", flush=True)
                    pod = gql_create_pod(
                        name=f"frc-train-{a.tag}",
                        gpu_id=gpu_id,
                        cloud=cloud,
                        image=a.image,
                        volume_gb=a.volume,
                        container_gb=a.disk,
                        pubkey=pubkey,
                        min_vcpu=a.min_vcpu,
                        min_ram=a.min_ram,
                    )
                    if pod and pod.get("id"):
                        chosen_cloud, chosen_gpu = cloud, gpu_id
                        break
                except SystemExit as e:
                    last_err = str(e)
                    print(f"  unavailable ({gpu_id}/{cloud}): {last_err[:120]}", flush=True)
            if pod and pod.get("id"):
                break
        if not pod or not pod.get("id"):
            raise SystemExit(f"Could not provision any requested GPU: {last_err}")

        st = {
            "provider": "runpod",
            "pod_id": pod["id"],
            "name": pod.get("name"),
            "gpu": (pod.get("machine") or {}).get("gpuDisplayName") or chosen_gpu,
            "cloud": chosen_cloud,
            "cost_per_hr": pod.get("costPerHr"),
        }
        all_st[a.tag] = st
        save_all(all_st)
        print(f"Created pod_id={st['pod_id']} gpu={st['gpu']} cost=${st.get('cost_per_hr')}/hr", flush=True)

    wait_ssh(a.tag, st, timeout_s=600)
    print(f"READY tag={a.tag} pod={st['pod_id']} gpu={st.get('gpu')} cost=${st.get('cost_per_hr')}/hr ssh={st['ssh_host']}:{st['ssh_port']}", flush=True)


def cmd_status(a) -> None:
    all_st = load_all()
    if not all_st:
        print("No training pods recorded.")
        return
    for tag, st in list(all_st.items()):
        try:
            refresh_st(st)
            all_st[tag] = st
            save_all(all_st)
            print(f"{tag:14s} id={st['pod_id']} gpu={st.get('gpu')} status={st.get('desired_status')} "
                  f"cost=${st.get('cost_per_hr')}/hr ssh={st.get('ssh_host')}:{st.get('ssh_port')}")
        except SystemExit as e:
            print(f"{tag:14s} id={st.get('pod_id')} ERROR: {e}")


def cmd_ssh(a) -> None:
    st = load_all().get(a.tag)
    if not st:
        raise SystemExit(f"Unknown tag {a.tag}")
    refresh_st(st)
    cmd = " ".join(a.cmd)
    r = rc.ssh_run(st, cmd, check=False)
    sys.exit(r.returncode)


def cmd_rsync(a) -> None:
    st = load_all().get(a.tag)
    if not st:
        raise SystemExit(f"Unknown tag {a.tag}")
    refresh_st(st)
    kh = rc.HERE / f".known_hosts_{st['pod_id']}"
    ssh_cmd = f"ssh -i {rc.ssh_key_path()} -p {st['ssh_port']} -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile={kh} -o LogLevel=ERROR"
    src = a.src.replace("POD:", f"root@{st['ssh_host']}:")
    dst = a.dst.replace("POD:", f"root@{st['ssh_host']}:")
    cmd = ["rsync", "-az", "--info=progress2", "-e", ssh_cmd, src, dst]
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


def cmd_terminate(a) -> None:
    all_st = load_all()
    st = all_st.get(a.tag)
    if not st:
        print(f"No pod for tag {a.tag}")
        return
    pid = st["pod_id"]
    print(f"Terminating RunPod pod {pid} (tag={a.tag})...", flush=True)
    gql_terminate_pod(pid)
    del all_st[a.tag]
    save_all(all_st)
    print(f"Terminated {pid}.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd_name", required=True)

    p_up = sub.add_parser("up")
    p_up.add_argument("--tag", required=True)
    p_up.add_argument("--gpu", default="NVIDIA RTX 6000 Ada Generation,NVIDIA L40S,NVIDIA GeForce RTX 4090,NVIDIA RTX PRO 6000 Blackwell Server Edition")
    p_up.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE"])
    p_up.add_argument("--fallback-secure", action="store_true", default=True)
    p_up.add_argument("--image", default=rc.DEFAULT_IMAGE)
    p_up.add_argument("--volume", type=int, default=100)
    p_up.add_argument("--disk", type=int, default=40)
    p_up.add_argument("--min-vcpu", type=int, default=8)
    p_up.add_argument("--min-ram", type=int, default=32)

    sub.add_parser("status")

    p_ssh = sub.add_parser("ssh")
    p_ssh.add_argument("--tag", required=True)
    p_ssh.add_argument("cmd", nargs=argparse.REMAINDER)

    p_rs = sub.add_parser("rsync")
    p_rs.add_argument("--tag", required=True)
    p_rs.add_argument("src")
    p_rs.add_argument("dst")

    p_term = sub.add_parser("terminate")
    p_term.add_argument("--tag", required=True)

    a = ap.parse_args()
    if a.cmd_name == "up":
        cmd_up(a)
    elif a.cmd_name == "status":
        cmd_status(a)
    elif a.cmd_name == "ssh":
        if a.cmd and a.cmd[0] == "--":
            a.cmd = a.cmd[1:]
        cmd_ssh(a)
    elif a.cmd_name == "rsync":
        cmd_rsync(a)
    elif a.cmd_name == "terminate":
        cmd_terminate(a)


if __name__ == "__main__":
    main()
