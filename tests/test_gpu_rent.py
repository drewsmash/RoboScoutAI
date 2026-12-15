from fastapi.testclient import TestClient

from app import app
from ramscout.gpu_rent import status


client = TestClient(app)


def test_gpu_rent_status_lists_providers():
    st = status()
    ids = {p["id"] for p in st["providers"]}
    assert ids >= {"runpod", "vast"}
    assert st["cli_ready"] is True
    assert "GPU_RENTAL" in st["docs"]


def test_gpu_rental_api():
    res = client.get("/api/gpu/rental")
    assert res.status_code == 200
    body = res.json()
    assert len(body["providers"]) >= 2
    assert "alias" in body
