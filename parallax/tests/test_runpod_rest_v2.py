"""team1241: the RunPod client speaks REST v2 (v1 was retired on 2026-11-15)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

RUNPOD = Path(__file__).resolve().parents[1] / "deploy" / "runpod"
sys.path.insert(0, str(RUNPOD))
if "runpod_cli" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("runpod_cli", RUNPOD / "runpod_cli.py")
    sys.modules["runpod_cli"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["runpod_cli"])
cli = sys.modules["runpod_cli"]


def _body(gpus):
    return cli.build_create_body(name="frc", gpus=gpus, cloud="SECURE", image="img", volume_gb=150,
                                 container_gb=40, pubkey="ssh-ed25519 AAAA k", min_vcpu=8, min_ram=32)


def test_base_url_is_v2():
    assert cli.REST == "https://api.runpod.io/v2"


def test_pod_view_maps_v2_onto_v1_names():
    pod = {"id": "p", "status": "RUNNING", "cost": 0.79, "startedAt": "2026-12-10T20:00:00Z",
           "gpu": {"id": "NVIDIA L40S", "count": 1},
           "ssh": {"direct": {"host": "1.2.3.4", "port": 40022, "username": "root", "command": "ssh"},
                   "proxy": None}}
    v = cli.pod_view(pod)
    assert v["desiredStatus"] == "RUNNING" and v["costPerHr"] == 0.79
    assert v["publicIp"] == "1.2.3.4" and v["portMappings"] == {"22": 40022}
    assert v["lastStartedAt"] == "2026-12-10T20:00:00Z"


def test_pod_view_falls_back_to_runtime_ports_and_maps_status():
    pod = {"status": "STARTING", "ssh": {"direct": None, "proxy": None},
           "runtime": {"ports": [{"private": 22, "public": 41000, "type": "tcp", "ip": "5.6.7.8"}]}}
    v = cli.pod_view(pod)
    assert v["desiredStatus"] == "RUNNING"            # v1 stayed RUNNING while starting
    assert v["publicIp"] == "5.6.7.8" and v["portMappings"] == {"22": 41000}
    assert cli.pod_view({"status": "EXITED"})["desiredStatus"] == "EXITED"
    assert cli.pod_view({"status": "PROVISIONING"})["publicIp"] is None


def test_create_pod_tries_each_gpu_until_one_is_placed():
    sent = []

    def req(method, url, body=None, timeout=60):
        sent.append((method, url, body))
        if body["gpu"]["id"] == "NVIDIA L40S":
            raise cli.RunPodHTTPError("HTTP 400: no capacity", 400)
        return {"id": "pod1", "status": "PROVISIONING", "cost": 0.59}

    pod = cli.create_pod(_body(["NVIDIA L40S", "NVIDIA A40"]), request=req, out=lambda m: None)
    assert pod["id"] == "pod1" and pod["costPerHr"] == 0.59
    assert [b["gpu"]["id"] for _, _, b in sent] == ["NVIDIA L40S", "NVIDIA A40"]
    assert all(m == "POST" and u == f"{cli.REST}/pods" for m, u, _ in sent)
    assert all(not any(k.startswith("_") for k in b) for _, _, b in sent)


def test_create_pod_stops_on_errors_that_are_not_capacity():
    def req(method, url, body=None, timeout=60):
        raise cli.RunPodHTTPError("HTTP 401: bad key", 401)
    with pytest.raises(cli.RunPodHTTPError):
        cli.create_pod(_body(["NVIDIA L40S", "NVIDIA A40"]), request=req, out=lambda m: None)


def test_create_pod_reports_when_no_gpu_is_placed():
    def req(method, url, body=None, timeout=60):
        raise cli.RunPodHTTPError("HTTP 400: no capacity", 400)
    with pytest.raises(SystemExit, match="no GPU type could be placed"):
        cli.create_pod(_body(["NVIDIA L40S", "NVIDIA A40"]), request=req, out=lambda m: None)


def test_pod_action_uses_the_action_endpoint():
    calls = []
    cli.pod_action("p1", "stop", request=lambda m, u, b=None, timeout=60: calls.append((m, u, b)))
    assert calls == [("POST", f"{cli.REST}/pods/p1/action", {"action": "stop"})]
