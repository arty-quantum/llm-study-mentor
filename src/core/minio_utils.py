from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import os

from minio import Minio
from minio.error import S3Error

from src.core.config import CONFIG


@dataclass
class MinioConfig:
    enabled: bool
    endpoint: str
    access_key: str
    secret_key: str
    region: Optional[str]
    docs_bucket: str
    artifacts_bucket: str
    docs_prefix: str


def load_minio_config() -> MinioConfig:
    """
    Load MinIO configuration from app_config + environment variables.

    This is OSS-friendly and generic:
    - No assumption about your bucket names or directory layout.
    - app_config defines which env var names to use.
    """
    cfg = CONFIG.raw.get("minio", {}) or {}

    enabled = bool(cfg.get("enabled", False))
    endpoint = cfg.get("endpoint", "http://minio:9000")

    access_key_env = cfg.get("access_key_env", "MINIO_ACCESS_KEY")
    secret_key_env = cfg.get("secret_key_env", "MINIO_SECRET_KEY")
    region_env = cfg.get("region_env", "MINIO_REGION")
    docs_bucket_env = cfg.get("docs_bucket_env", "MINIO_DOCS_BUCKET")
    artifacts_bucket_env = cfg.get("artifacts_bucket_env", "MINIO_ARTIFACTS_BUCKET")

    access_key = os.getenv(access_key_env, "minioadmin")
    secret_key = os.getenv(secret_key_env, "minioadmin")
    region = os.getenv(region_env, "us-east-1")
    docs_bucket = os.getenv(docs_bucket_env, "docs")
    artifacts_bucket = os.getenv(artifacts_bucket_env, "artifacts")
    docs_prefix = cfg.get("docs_prefix", "")

    return MinioConfig(
        enabled=enabled,
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        region=region,
        docs_bucket=docs_bucket,
        artifacts_bucket=artifacts_bucket,
        docs_prefix=docs_prefix,
    )


def get_minio_client() -> Minio:
    cfg = load_minio_config()
    if not cfg.enabled:
        raise RuntimeError("MinIO is disabled in config.minio.enabled; enable it to use MinIO-backed RAG.")

    endpoint = cfg.endpoint.replace("http://", "").replace("https://", "")
    secure = cfg.endpoint.startswith("https://")

    client = Minio(
        endpoint=endpoint,
        access_key=cfg.access_key,
        secret_key=cfg.secret_key,
        secure=secure,
        region=cfg.region,
    )
    return client


def iter_objects(client: Minio, bucket_name: str, prefix: str | None = None) -> Iterable[str]:
    """
    Yield object names from the given bucket (optionally under a prefix).
    """
    for obj in client.list_objects(bucket_name, prefix=prefix, recursive=True):
        yield obj.object_name


def download_object_bytes(client: Minio, bucket_name: str, object_name: str) -> bytes:
    """
    Read the contents of a single object from MinIO into memory.
    """
    try:
        response = client.get_object(bucket_name, object_name)
        data = response.read()
        response.close()
        response.release_conn()
        return data
    except S3Error as exc:
        raise RuntimeError(f"Failed to download MinIO object {bucket_name}/{object_name}: {exc}") from exc
