"""Comprehensive security tests for URL media intake, SSRF defense, and DNS rebinding prevention."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from api.media.upload import (
    SSRFSafeTransport,
    stream_url_to_temp,
    validate_url_for_intake,
)
from shared.contracts import AppError, ErrorCode


def test_validate_url_schemes() -> None:
    """Only http and https schemes are permitted."""
    validate_url_for_intake("http://example.com/video.mp4")
    validate_url_for_intake("https://example.com/video.mp4")

    for scheme in ["file:///etc/passwd", "ftp://example.com/file", "gopher://example.com"]:
        with pytest.raises(AppError) as exc_info:
            validate_url_for_intake(scheme)
        assert exc_info.value.detail.code == ErrorCode.INVALID_REQUEST
        assert exc_info.value.http_status == 400


def test_validate_url_blocks_private_and_local_ips() -> None:
    """Localhost, private IPv4, CGNAT, link-local metadata, and loopback are blocked."""
    blocked_urls = [
        "http://localhost/video.mp4",
        "http://ip6-localhost/video.mp4",
        "http://127.0.0.1/video.mp4",
        "http://127.0.0.2/video.mp4",
        "http://10.0.0.1/video.mp4",
        "http://172.16.0.1/video.mp4",
        "http://192.168.1.1/video.mp4",
        "http://169.254.169.254/latest/meta-data/",  # Cloud metadata
        "http://100.64.0.1/video.mp4",  # Carrier-grade NAT (RFC 6598)
        "http://0.0.0.0/video.mp4",
    ]
    for url in blocked_urls:
        with pytest.raises(AppError) as exc_info:
            validate_url_for_intake(url)
        assert exc_info.value.detail.code == ErrorCode.INVALID_REQUEST
        assert exc_info.value.http_status == 400
        assert exc_info.value.detail.details.get("reason") in (
            "ssrf_protection_blocked",
            "missing_hostname",
        )


def test_validate_url_blocks_ipv6_private_and_mapped() -> None:
    """IPv6 loopback, link-local, and IPv4-mapped IPv6 addresses are blocked."""
    blocked_urls = [
        "http://[::1]/video.mp4",
        "http://[fe80::1]/video.mp4",
        "http://[fc00::1]/video.mp4",
        "http://[::ffff:127.0.0.1]/video.mp4",
        "http://[::ffff:169.254.169.254]/video.mp4",
        "http://[::ffff:10.0.0.1]/video.mp4",
    ]
    for url in blocked_urls:
        with pytest.raises(AppError) as exc_info:
            validate_url_for_intake(url)
        assert exc_info.value.detail.code == ErrorCode.INVALID_REQUEST
        assert exc_info.value.http_status == 400
        assert exc_info.value.detail.details.get("reason") == "ssrf_protection_blocked"


def test_dns_rebinding_prevention_at_transport() -> None:
    """Transport pins to validated IP and blocks connection if DNS resolves to private IP."""

    async def _run() -> None:
        transport = SSRFSafeTransport()
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(httpx.ConnectError) as exc_info:
                await client.get("http://127.0.0.1:9999/video.mp4")
            assert "forbidden" in str(exc_info.value).lower()

    asyncio.run(_run())


def test_stream_url_size_limit_and_temp_cleanup(tmp_path: Path) -> None:
    """Over-limit downloads raise 413 and clean up staged temp files immediately."""

    async def _run() -> None:
        media_root = tmp_path / "media"
        media_root.mkdir()

        class HugeStreamHandler(httpx.AsyncByteStream):
            async def __aiter__(self):
                for _ in range(20):
                    yield b"X" * 100

        def mock_stream_send(request, *args, **kwargs):
            return httpx.Response(
                200,
                headers={"content-length": "2000"},
                stream=HugeStreamHandler(),
                request=request,
            )

        with (
            patch("api.media.upload.validate_url_for_intake"),
            patch.object(httpx.AsyncClient, "send", side_effect=mock_stream_send),
        ):
            with pytest.raises(AppError) as exc_info:
                await stream_url_to_temp(
                    "https://example.com/large.mp4",
                    media_root,
                    max_upload_bytes=1000,
                )
            assert exc_info.value.detail.code == ErrorCode.FILE_TOO_LARGE
            assert exc_info.value.http_status == 413

        tmp_dir = media_root / "tmp"
        if tmp_dir.exists():
            assert len(list(tmp_dir.glob("*.tmp"))) == 0

    asyncio.run(_run())


def test_stream_url_timeout_and_temp_cleanup(tmp_path: Path) -> None:
    """Timeout during download raises 408 and cleans up staged temp files."""

    async def _run() -> None:
        media_root = tmp_path / "media"
        media_root.mkdir()

        def mock_stream_timeout(*args, **kwargs):
            raise httpx.TimeoutException("Read timed out")

        with (
            patch("api.media.upload.validate_url_for_intake"),
            patch.object(httpx.AsyncClient, "send", side_effect=mock_stream_timeout),
        ):
            with pytest.raises(AppError) as exc_info:
                await stream_url_to_temp(
                    "https://example.com/slow.mp4",
                    media_root,
                    max_upload_bytes=100_000,
                )
            assert exc_info.value.detail.code == ErrorCode.INVALID_REQUEST
            assert exc_info.value.http_status == 408
            assert exc_info.value.detail.details.get("reason") == "url_fetch_timeout"

        tmp_dir = media_root / "tmp"
        if tmp_dir.exists():
            assert len(list(tmp_dir.glob("*.tmp"))) == 0

    asyncio.run(_run())
