"""Unit and integration tests for optional S3 / MinIO storage integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from api.config import APISettings
from api.storage_s3 import S3StorageService, S3UploadResult


def test_s3_storage_disabled_by_default(tmp_path: Path) -> None:
    settings = APISettings(environment="test")
    assert settings.s3_enabled is False

    svc = S3StorageService(settings)
    assert svc.enabled is False

    dummy_file = tmp_path / "output.mp4"
    dummy_file.write_bytes(b"video-bytes")

    res = svc.upload_render_artifact("proj_1", "job_1", dummy_file)
    assert res is None


def test_s3_storage_upload_success(tmp_path: Path) -> None:
    settings = APISettings(
        environment="test",
        s3_enabled=True,
        s3_endpoint_url="http://localhost:9000",
        s3_bucket_name="test-bucket",
        s3_access_key_id="admin",
        s3_secret_access_key="secret",
    )
    mock_boto_client = MagicMock()
    mock_boto_client.generate_presigned_url.return_value = (
        "http://localhost:9000/test-bucket/projects/proj_1/renders/job_1/output.mp4?sig=123"
    )

    svc = S3StorageService(settings, client=mock_boto_client)
    assert svc.enabled is True

    test_file = tmp_path / "output.mp4"
    test_file.write_bytes(b"dummy-mp4-data")

    res = svc.upload_render_artifact("proj_1", "job_1", test_file, content_type="video/mp4")
    assert res is not None
    assert isinstance(res, S3UploadResult)
    assert res.bucket == "test-bucket"
    assert res.key == "projects/proj_1/renders/job_1/output.mp4"
    assert "output.mp4?sig=123" in res.download_url

    mock_boto_client.upload_file.assert_called_once_with(
        str(test_file),
        "test-bucket",
        "projects/proj_1/renders/job_1/output.mp4",
        ExtraArgs={"ContentType": "video/mp4"},
    )


def test_s3_storage_public_url_base(tmp_path: Path) -> None:
    settings = APISettings(
        environment="test",
        s3_enabled=True,
        s3_public_url_base="https://cdn.incubrix.io",
        s3_bucket_name="renders",
    )
    mock_boto_client = MagicMock()
    svc = S3StorageService(settings, client=mock_boto_client)

    test_file = tmp_path / "manifest.json"
    test_file.write_bytes(b"{}")

    res = svc.upload_render_artifact(
        "proj_pub", "job_pub", test_file, content_type="application/json"
    )
    assert res is not None
    assert (
        res.download_url
        == "https://cdn.incubrix.io/renders/projects/proj_pub/renders/job_pub/manifest.json"
    )
