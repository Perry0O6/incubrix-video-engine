"""S3-compatible object storage integration for render artifacts (Integration Standard #7)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from api.config import APISettings

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class S3UploadResult:
    bucket: str
    key: str
    download_url: str


class S3StorageService:
    """Optional S3 / MinIO storage service for uploading render outputs and generating download links.

    When `s3_enabled` is False, methods gracefully no-op, preserving local filesystem paths.
    """

    def __init__(self, settings: APISettings, client: Any | None = None) -> None:
        self._enabled = settings.s3_enabled
        self._endpoint_url = settings.s3_endpoint_url
        self._bucket = settings.s3_bucket_name
        self._region = settings.s3_region
        self._access_key = settings.s3_access_key_id
        self._secret_key = settings.s3_secret_access_key
        self._ttl = settings.s3_presigned_url_ttl_seconds
        self._public_base = settings.s3_public_url_base
        self._client = client

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import boto3
        from botocore.config import Config

        session = boto3.session.Session()
        client = session.client(
            "s3",
            endpoint_url=self._endpoint_url,
            region_name=self._region,
            aws_access_key_id=self._access_key,
            aws_secret_access_key=self._secret_key,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        self._client = client
        return client

    def ensure_bucket_exists(self) -> None:
        """Create bucket if it does not already exist."""
        if not self._enabled:
            return
        client = self._get_client()
        try:
            client.head_bucket(Bucket=self._bucket)
        except Exception:  # noqa: BLE001
            try:
                client.create_bucket(Bucket=self._bucket)
                _LOGGER.info("Created S3 bucket '%s'", self._bucket)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Could not verify or create bucket '%s': %s", self._bucket, exc)

    def upload_render_artifact(
        self,
        project_id: str,
        job_id: str,
        local_path: Path,
        content_type: str = "video/mp4",
    ) -> S3UploadResult | None:
        """Upload a rendered file to S3/MinIO and generate a presigned/public download URL."""
        if not self._enabled or not local_path.is_file():
            return None

        client = self._get_client()
        key = f"projects/{project_id}/renders/{job_id}/{local_path.name}"
        extra_args = {"ContentType": content_type}

        try:
            client.upload_file(str(local_path), self._bucket, key, ExtraArgs=extra_args)
            _LOGGER.info("Uploaded artifact to s3://%s/%s", self._bucket, key)

            if self._public_base:
                base = self._public_base.rstrip("/")
                download_url = f"{base}/{self._bucket}/{key}"
            elif self._endpoint_url:
                try:
                    download_url = client.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": self._bucket, "Key": key},
                        ExpiresIn=self._ttl,
                    )
                except Exception:  # noqa: BLE001
                    download_url = f"{self._endpoint_url.rstrip('/')}/{self._bucket}/{key}"
            else:
                download_url = client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self._bucket, "Key": key},
                    ExpiresIn=self._ttl,
                )

            return S3UploadResult(bucket=self._bucket, key=key, download_url=download_url)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error("Failed to upload render artifact to S3: %s", exc)
            return None
