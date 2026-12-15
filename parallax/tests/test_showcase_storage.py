"""showcase.storage: key safety, local round trips, S3 calls (fake client, no boto3)."""
from __future__ import annotations

import io

import pytest

from showcase import config
from showcase.storage import LocalStorage, S3Storage, check_key, content_type_for, md5_bytes


@pytest.mark.parametrize("key", ["", "/abs", "../x", "a/../../x", "a//b", "a/./b", "a\\b",
                                 "a/b/..", "x\x00y", "."])
def test_check_key_rejects_escapes(key):
    with pytest.raises(ValueError):
        check_key(key)


@pytest.mark.parametrize("key", ["site/index.json", "media/2026cur/2026cur_qm8/hud.mp4",
                                 "site/events/2026cur/teams/254.json", "a/b..c/d"])
def test_check_key_accepts_normal_keys(key):
    assert check_key(key) == key


def test_content_types():
    assert content_type_for("a/b.json") == "application/json"
    assert content_type_for("a/b.mp4") == "video/mp4"
    assert content_type_for("a/b.jpg") == "image/jpeg"
    assert content_type_for("a/b.bin") == "application/octet-stream"


def test_local_round_trip(tmp_path):
    st = LocalStorage(tmp_path / "root")
    assert st.get_bytes("site/x.json") is None
    assert st.head("site/x.json") is None and not st.exists("site/x.json")
    st.put_bytes("site/x.json", b'{"a":1}', "application/json", "public, max-age=60")
    assert st.get_bytes("site/x.json") == b'{"a":1}'
    h = st.head("site/x.json")
    assert h["size"] == 7 and h["md5"] == md5_bytes(b'{"a":1}') == st.etag("site/x.json")
    src = tmp_path / "v.mp4"
    src.write_bytes(b"\x00" * 1000)
    st.put_file("media/e/m/hud.mp4", src, "video/mp4")
    assert st.size("media/e/m/hud.mp4") == 1000
    assert st.local_path("media/e/m/hud.mp4").is_file()
    assert sorted(st.list("site/")) == ["site/x.json"]
    assert sorted(st.list()) == ["media/e/m/hud.mp4", "site/x.json"]
    st.delete("media/e/m/hud.mp4")
    assert not st.exists("media/e/m/hud.mp4")
    assert not (tmp_path / "root" / "media").exists()      # empty folders pruned
    with pytest.raises(ValueError):
        st.get_bytes("../outside.json")


def test_local_md5_cache_tracks_rewrites(tmp_path):
    st = LocalStorage(tmp_path)
    st.put_bytes("a.json", b"1")
    first = st.head("a.json")["md5"]
    st.put_bytes("a.json", b"22")
    assert st.head("a.json")["md5"] != first


class _NotFound(Exception):
    response = {"Error": {"Code": "404"}}


class FakeS3:
    def __init__(self):
        self.objects, self.calls = {}, []

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _NotFound()
        return {"Body": io.BytesIO(self.objects[Key]["Body"])}

    def put_object(self, Bucket, Key, Body, **kw):
        self.calls.append(("put", Key, kw))
        self.objects[Key] = {"Body": Body, **kw}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _NotFound()
        o = self.objects[Key]
        return {"ContentLength": len(o["Body"]), "ETag": '"abc-2"',
                "Metadata": o.get("Metadata", {}), "ContentType": o.get("ContentType")}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        if ContinuationToken is None and len(keys) > 1:
            return {"Contents": [{"Key": keys[0]}], "IsTruncated": True,
                    "NextContinuationToken": "t"}
        return {"Contents": [{"Key": k} for k in (keys[1:] if ContinuationToken else keys)],
                "IsTruncated": False}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        return f"https://bucket.example/{Params['Key']}?exp={ExpiresIn}"


def _s3(monkeypatch):
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bkt")
    return S3Storage(config.load(), client=FakeS3())


def test_s3_put_get_head_list(monkeypatch):
    st = _s3(monkeypatch)
    assert st.get_bytes("site/x.json") is None and st.head("site/x.json") is None
    st.put_bytes("site/x.json", b"{}", "application/json", "public, max-age=60")
    _, key, kw = st.client.calls[-1]
    assert key == "site/x.json" and kw["CacheControl"] == "public, max-age=60"
    assert kw["Metadata"]["md5"] == md5_bytes(b"{}")
    assert st.get_bytes("site/x.json") == b"{}"
    # md5 comes from metadata, not the (multipart-looking) ETag
    assert st.head("site/x.json")["md5"] == md5_bytes(b"{}")
    st.put_bytes("site/y.json", b"[]")
    assert list(st.list("site/")) == ["site/x.json", "site/y.json"]       # paginated
    assert st.presigned_get("media/a.mp4", 60).endswith("media/a.mp4?exp=60")
    st.delete("site/x.json")
    assert not st.exists("site/x.json")
    with pytest.raises(ValueError):
        st.put_bytes("../x.json", b"")


def test_settings_backend_and_media_origin(monkeypatch, tmp_path):
    for k in ("AWS_S3_BUCKET_NAME", "S3_BUCKET", "AWS_ENDPOINT_URL", "S3_ENDPOINT", "S3_URL_STYLE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SHOWCASE_DATA_DIR", str(tmp_path))
    s = config.load()
    assert s.backend == "local" and s.data_dir == tmp_path.resolve() and s.media_origin() == ""
    monkeypatch.setenv("S3_BUCKET", "bkt")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://t3.storage.dev")
    s = config.load()
    assert s.backend == "s3" and s.media_origin() == "https://bkt.t3.storage.dev"
    monkeypatch.setenv("S3_URL_STYLE", "path")
    assert config.load().media_origin() == "https://t3.storage.dev"
