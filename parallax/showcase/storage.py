"""Object storage for the showcase: a local folder (development) or an S3 bucket.

The publisher writes, the site reads; both go through this one small interface
so the same code runs against ``data/showcase/`` on a laptop and the Railway
bucket in production.

Keys are ``/``-separated paths relative to the root (``site/index.json``,
``media/2026cur/2026cur_qm8/hud.mp4``). ``check_key`` rejects anything that
could escape the root (``..``, absolute paths, backslashes, empty segments), in
BOTH backends: an S3 key cannot escape a bucket, but the site must answer the
same way whichever backend is behind it.

Change detection: every put records the MD5 of the bytes. S3 keeps it as user
metadata ``md5`` (a multipart upload's ETag is not an MD5, so the ETag alone
cannot be trusted for videos); the local backend hashes the file on demand.
``head()['md5']`` is that value either way.

boto3 is imported only when an S3Storage is built, so local mode (and the
tests) need no boto3.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Iterator, Optional

_BAD_SEGMENT = re.compile(r"^\.{1,2}$")

CONTENT_TYPES = {".json": "application/json", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".png": "image/png", ".mp4": "video/mp4"}


def check_key(key: str) -> str:
    """``key`` if it is a safe relative object key, else ValueError."""
    if not isinstance(key, str) or not key or len(key) > 512:
        raise ValueError("bad key")
    if key.startswith("/") or "\\" in key or "\x00" in key:
        raise ValueError("bad key")
    for seg in key.split("/"):
        if not seg or _BAD_SEGMENT.match(seg):
            raise ValueError("bad key")
    return key


VERSION_HEX = 10


def versioned(url: str, md5: Optional[str]) -> str:
    """A media reference with its content version: ``a/b.mp4`` + md5 ->
    ``a/b.mp4?v=<first 10 hex>``. Republishing different bytes under the same
    key changes the URL, so browsers and CDNs may cache media forever.
    An existing ``?v=`` is replaced; no md5 -> the bare reference."""
    base = unversioned(url)
    return f"{base}?v={md5[:VERSION_HEX]}" if base and md5 else base


def unversioned(url: Optional[str]) -> Optional[str]:
    """The storage-relative path of a (possibly versioned) media reference."""
    if url is None:
        return None
    return str(url).split("?", 1)[0].split("#", 1)[0]


def content_type_for(key: str) -> str:
    return CONTENT_TYPES.get(os.path.splitext(key)[1].lower(), "application/octet-stream")


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def md5_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Storage:
    """Interface. ``head`` -> {size, etag, md5, content_type} or None."""
    backend = "base"

    def get_bytes(self, key: str) -> Optional[bytes]: ...
    def put_bytes(self, key: str, data: bytes, content_type: Optional[str] = None,
                  cache_control: Optional[str] = None) -> None: ...
    def put_file(self, key: str, path, content_type: Optional[str] = None,
                 cache_control: Optional[str] = None) -> None: ...
    def head(self, key: str) -> Optional[dict]: ...
    def list(self, prefix: str = "") -> Iterator[str]: ...
    def delete(self, key: str) -> None: ...

    def exists(self, key: str) -> bool:
        return self.head(key) is not None

    def size(self, key: str) -> Optional[int]:
        h = self.head(key)
        return h["size"] if h else None

    def etag(self, key: str) -> Optional[str]:
        h = self.head(key)
        return h["etag"] if h else None

    def presigned_get(self, key: str, ttl_s: int) -> Optional[str]:
        """A URL the browser can GET (with Range) directly, or None (local)."""
        return None

    def local_path(self, key: str) -> Optional[Path]:
        """The file behind ``key`` when the backend is a local folder."""
        return None

    def describe(self) -> str:
        return self.backend


class LocalStorage(Storage):
    backend = "local"

    def __init__(self, root):
        self.root = Path(root).resolve()
        self._md5_cache: dict = {}          # path -> (size, mtime_ns, md5)

    def _p(self, key: str) -> Path:
        p = (self.root / check_key(key)).resolve()
        if self.root not in p.parents:
            raise ValueError("bad key")
        return p

    def local_path(self, key):
        p = self._p(key)
        return p if p.is_file() else None

    def get_bytes(self, key):
        p = self._p(key)
        try:
            return p.read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None

    def _write_atomic(self, p: Path, writer) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=p.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                writer(f)
            os.chmod(tmp, 0o644)
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def put_bytes(self, key, data, content_type=None, cache_control=None):
        self._write_atomic(self._p(key), lambda f: f.write(data))

    def put_file(self, key, path, content_type=None, cache_control=None):
        def copy(f):
            with open(path, "rb") as src:
                shutil.copyfileobj(src, f, 1 << 20)
        self._write_atomic(self._p(key), copy)

    def head(self, key):
        p = self._p(key)
        try:
            st = p.stat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        if not p.is_file():
            return None
        hit = self._md5_cache.get(str(p))
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            md5 = hit[2]
        else:
            md5 = md5_file(p)
            self._md5_cache[str(p)] = (st.st_size, st.st_mtime_ns, md5)
        return {"size": st.st_size, "etag": md5, "md5": md5,
                "content_type": content_type_for(key)}

    def list(self, prefix=""):
        base = self.root
        if prefix:
            check_key(prefix.rstrip("/"))
        if not base.is_dir():
            return
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith(".tmp-"):
                k = p.relative_to(base).as_posix()
                if k.startswith(prefix):
                    yield k

    def delete(self, key):
        p = self._p(key)
        p.unlink(missing_ok=True)
        # prune now-empty folders up to the root
        d = p.parent
        while d != self.root and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            d = d.parent

    def describe(self):
        return f"local {self.root}"


class S3Storage(Storage):
    backend = "s3"

    def __init__(self, settings, client=None):
        self.bucket = settings.s3_bucket
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client(
                "s3", endpoint_url=settings.s3_endpoint or None,
                region_name=settings.s3_region or "auto",
                aws_access_key_id=settings.s3_access_key or None,
                aws_secret_access_key=settings.s3_secret_key or None,
                config=Config(signature_version="s3v4",
                              retries={"max_attempts": 5, "mode": "standard"},
                              s3={"addressing_style": "path" if settings.s3_url_style == "path"
                                  else "virtual"}))
        self.client = client

    @staticmethod
    def _missing(err) -> bool:
        code = str(((getattr(err, "response", None) or {}).get("Error") or {}).get("Code", ""))
        return code in ("404", "NoSuchKey", "NotFound")

    def get_bytes(self, key):
        try:
            r = self.client.get_object(Bucket=self.bucket, Key=check_key(key))
        except Exception as e:                       # botocore ClientError
            if self._missing(e):
                return None
            raise
        return r["Body"].read()

    def _extra(self, key, content_type, cache_control, md5) -> dict:
        extra = {"ContentType": content_type or content_type_for(key), "Metadata": {"md5": md5}}
        if cache_control:
            extra["CacheControl"] = cache_control
        return extra

    def put_bytes(self, key, data, content_type=None, cache_control=None):
        extra = self._extra(key, content_type, cache_control, md5_bytes(data))
        self.client.put_object(Bucket=self.bucket, Key=check_key(key), Body=data, **extra)

    def put_file(self, key, path, content_type=None, cache_control=None):
        from boto3.s3.transfer import TransferConfig
        extra = self._extra(key, content_type, cache_control, md5_file(path))
        self.client.upload_file(str(path), self.bucket, check_key(key), ExtraArgs=extra,
                                Config=TransferConfig(multipart_threshold=16 << 20,
                                                      multipart_chunksize=16 << 20,
                                                      max_concurrency=4))

    def head(self, key):
        try:
            r = self.client.head_object(Bucket=self.bucket, Key=check_key(key))
        except Exception as e:
            if self._missing(e):
                return None
            raise
        etag = str(r.get("ETag") or "").strip('"')
        md5 = (r.get("Metadata") or {}).get("md5") or ("" if "-" in etag else etag)
        return {"size": int(r.get("ContentLength") or 0), "etag": etag, "md5": md5 or None,
                "content_type": r.get("ContentType")}

    def list(self, prefix=""):
        if prefix:
            check_key(prefix.rstrip("/"))
        token = None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            r = self.client.list_objects_v2(**kw)
            for o in r.get("Contents") or []:
                yield o["Key"]
            if not r.get("IsTruncated"):
                return
            token = r.get("NextContinuationToken")

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=check_key(key))

    def presigned_get(self, key, ttl_s):
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": check_key(key),
                                  "ResponseContentType": content_type_for(key)},
            ExpiresIn=int(ttl_s))

    def describe(self):
        return f"s3 bucket {self.bucket}"


def from_settings(settings, backend: Optional[str] = None) -> Storage:
    """The storage ``settings`` name; ``backend`` ('local'|'s3') overrides."""
    backend = backend or settings.backend
    if backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("S3 storage needs AWS_S3_BUCKET_NAME (or S3_BUCKET)")
        return S3Storage(settings)
    return LocalStorage(settings.data_dir)
