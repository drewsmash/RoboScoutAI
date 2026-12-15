"""Showcase settings, read from the environment (Railway variables in production).

Storage is S3 when a bucket is named (Railway bucket / Tigris / R2 / AWS), else a
local folder. The variable names are the ones a Railway bucket injects
(``AWS_S3_BUCKET_NAME``, ``AWS_ENDPOINT_URL``, ...), with the generic ``S3_*``
spellings as fallbacks, the same as the gt-crowd app.

Read lazily through ``load()`` (not at import) so the publisher can fill the
environment from the repo ``.env`` first and tests can monkeypatch it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO / "data" / "showcase"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    s3_bucket: str
    s3_endpoint: str
    s3_region: str
    s3_access_key: str
    s3_secret_key: str
    s3_url_style: str          # virtual | path
    presign_ttl_s: int
    data_cache_ttl_s: int
    data_cache_max_mb: int
    port: int

    @property
    def backend(self) -> str:
        return "s3" if self.s3_bucket else "local"

    def media_origin(self) -> str:
        """Scheme + host the browser fetches presigned media from (for the CSP),
        or "" in local mode."""
        if not self.s3_bucket:
            return ""
        ep = (self.s3_endpoint or "https://s3.amazonaws.com").rstrip("/")
        scheme, _, host = ep.partition("://")
        if not host:
            scheme, host = "https", ep
        if self.s3_url_style != "path":
            host = f"{self.s3_bucket}.{host}"
        return f"{scheme}://{host}"


def load() -> Settings:
    env = os.environ.get
    return Settings(
        data_dir=Path(env("SHOWCASE_DATA_DIR") or DEFAULT_DATA_DIR).resolve(),
        s3_bucket=env("AWS_S3_BUCKET_NAME", "") or env("S3_BUCKET", ""),
        s3_endpoint=env("AWS_ENDPOINT_URL", "") or env("S3_ENDPOINT", ""),
        s3_region=env("AWS_DEFAULT_REGION", "") or "auto",
        s3_access_key=env("AWS_ACCESS_KEY_ID", ""),
        s3_secret_key=env("AWS_SECRET_ACCESS_KEY", ""),
        s3_url_style=(env("S3_URL_STYLE", "") or "virtual").strip().lower(),
        presign_ttl_s=_int("PRESIGN_TTL_S", 6 * 3600),
        data_cache_ttl_s=_int("DATA_CACHE_TTL_S", 60),
        data_cache_max_mb=_int("DATA_CACHE_MAX_MB", 64),
        port=_int("PORT", 8090),
    )
