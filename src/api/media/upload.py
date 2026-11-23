"""Bounded chunked upload streaming, incremental SHA-256, and atomic promotion (Phase B)."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import socket
import stat
import urllib.parse
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpcore._backends.anyio as anyio_backend
import httpx
from httpcore import AsyncNetworkStream
from httpcore._exceptions import ConnectError

from api.storage import _fsync_dir
from shared.contracts import AppError, ErrorCode


class AsyncChunkReader(Protocol):
    """Minimal async upload reader protocol compatible with FastAPI `UploadFile`."""

    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class StagedUpload:
    """Immutable metadata of a bounded, fsynced temporary upload file."""

    temp_path: Path
    sha256: str
    size_bytes: int


def _ensure_safe_dir(base_dir: Path, subdir: str) -> Path:
    """Resolve and create a safe subdirectory under `base_dir` with component-wise symlink checks."""
    if not subdir or "\x00" in subdir or "\\" in subdir:
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Invalid media storage subdirectory.",
            http_status=500,
            details={"reason": "unsafe_media_storage_path"},
        )
    sub_parts = Path(subdir).parts
    if any(p in ("", "..") for p in sub_parts) or Path(subdir).is_absolute():
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Configured media storage subdirectory escapes storage root.",
            http_status=500,
            details={"reason": "unsafe_media_storage_path"},
        )

    original_base = Path(base_dir)
    if os.path.lexists(original_base):
        st = os.lstat(original_base)
        if stat.S_ISLNK(st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media storage root must not be a symlink.",
                http_status=500,
                details={"reason": "media_storage_symlink_blocked"},
            )
        if not stat.S_ISDIR(st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media storage root must be a directory.",
                http_status=500,
                details={"reason": "unsafe_media_storage_path"},
            )
    else:
        try:
            os.makedirs(str(original_base), mode=0o700, exist_ok=True)
        except OSError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Failed to create media storage root: {exc.strerror}",
                http_status=500,
                details={"reason": "media_storage_root_creation_failed"},
            ) from exc
        st = os.lstat(original_base)
        if stat.S_ISLNK(st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media storage root must not be a symlink.",
                http_status=500,
                details={"reason": "media_storage_symlink_blocked"},
            )
        if not stat.S_ISDIR(st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media storage root must be a directory.",
                http_status=500,
                details={"reason": "unsafe_media_storage_path"},
            )

    canonical_root = original_base.resolve()
    current = canonical_root
    for part in sub_parts:
        if part in ("", "."):
            continue
        current = current / part

        if os.path.lexists(current):
            st = os.lstat(current)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media storage subdirectory must not be a symlink.",
                    http_status=500,
                    details={"reason": "media_storage_symlink_blocked"},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media storage subdirectory component is not a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )
        else:
            try:
                os.mkdir(str(current), 0o700)
            except FileExistsError:
                pass
            st = os.lstat(current)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media storage subdirectory must not be a symlink.",
                    http_status=500,
                    details={"reason": "media_storage_symlink_blocked"},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media storage subdirectory component is not a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )

        try:
            current.resolve().relative_to(canonical_root)
        except ValueError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Configured media storage subdirectory escapes storage root.",
                http_status=500,
                details={"reason": "unsafe_media_storage_path"},
            ) from exc

    return current


async def stream_upload_to_temp(
    upload: AsyncChunkReader,
    media_root: Path,
    *,
    max_upload_bytes: int,
    chunk_bytes: int = 65_536,
) -> StagedUpload:
    """Stream an upload in bounded chunks to a `0o600` temp file with incremental SHA-256.

    Never reads the entire upload into memory. Rejects zero-byte uploads (`400`) and
    uploads exceeding `max_upload_bytes` (`413`), cleaning up incomplete temp files on
    every error path.
    """
    tmp_dir = _ensure_safe_dir(media_root, "tmp")
    temp_path = tmp_dir / f".upload.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    digest = hashlib.sha256()
    total_bytes = 0
    succeeded = False

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(temp_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Temporary upload file is not a regular file.",
                http_status=500,
                details={"reason": "unsafe_temp_file"},
            )
        with os.fdopen(fd, "wb", closefd=False) as fh:
            while True:
                chunk = await upload.read(chunk_bytes)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise AppError(
                        ErrorCode.FILE_TOO_LARGE,
                        f"Uploaded media exceeds maximum allowed size of {max_upload_bytes} bytes.",
                        http_status=413,
                        details={"max_upload_bytes": max_upload_bytes},
                    )
                fh.write(chunk)
                digest.update(chunk)
            if total_bytes == 0:
                raise AppError(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    "Uploaded media file must not be empty.",
                    http_status=400,
                    details={"reason": "empty_upload"},
                )
            fh.flush()
        os.fsync(fd)
        succeeded = True
    finally:
        os.close(fd)
        if not succeeded:
            with suppress(OSError):
                temp_path.unlink()

    return StagedUpload(temp_path=temp_path, sha256=digest.hexdigest(), size_bytes=total_bytes)


def is_ip_blocked(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address belongs to non-global, private, loopback, or reserved ranges."""
    return (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


class SSRFSafeBackend(anyio_backend.AnyIOBackend):
    """Network backend enforcing SSRF checks at socket level and pinning connection to validated IP."""

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> AsyncNetworkStream:
        try:
            addrinfo = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ConnectError(f"DNS resolution failed for {host}: {exc}") from exc
        if not addrinfo:
            raise ConnectError(f"Host {host} resolved to no IP addresses.")

        for res in addrinfo:
            ip_str = res[4][0]
            try:
                ip_obj = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if is_ip_blocked(ip_obj):
                raise ConnectError(
                    f"Access to private/local network address ({ip_str}) is forbidden."
                )

        # Pin the TCP connection to the first validated IP address to prevent DNS rebinding
        pinned_ip = addrinfo[0][4][0]
        stream = await super().connect_tcp(
            pinned_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

        # Defense-in-depth: check connected socket's peer address
        try:
            raw_sock = getattr(stream, "_raw_socket", None)
            if raw_sock is not None:
                peer_ip = raw_sock.getpeername()[0]
                if is_ip_blocked(ipaddress.ip_address(peer_ip)):
                    await stream.aclose()
                    raise ConnectError(f"Connected peer address ({peer_ip}) is forbidden.")
        except (AttributeError, OSError, ValueError):
            pass

        return stream


class SSRFSafeTransport(httpx.AsyncHTTPTransport):
    """Async transport with SSRF-safe connection backend that prevents DNS rebinding."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pool._network_backend = SSRFSafeBackend()


def validate_url_for_intake(raw_url: str) -> urllib.parse.SplitResult:
    """Validate URL scheme and resolve DNS to block SSRF attempts to private/internal IPs."""
    try:
        parsed = urllib.parse.urlsplit(raw_url.strip())
    except Exception as exc:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"Invalid URL: {exc}",
            http_status=400,
            details={"reason": "invalid_url"},
        ) from exc

    if parsed.scheme.lower() not in ("http", "https"):
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"URL scheme '{parsed.scheme}' is not supported. Only http and https are allowed.",
            http_status=400,
            details={"reason": "unsupported_url_scheme", "scheme": parsed.scheme},
        )

    hostname = parsed.hostname
    if not hostname:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "URL must contain a valid hostname.",
            http_status=400,
            details={"reason": "missing_hostname"},
        )

    if hostname.lower() in ("localhost", "ip6-localhost", "ip6-loopback"):
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"Access to local host '{hostname}' is forbidden.",
            http_status=400,
            details={"reason": "ssrf_protection_blocked", "hostname": hostname},
        )

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addrinfo = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"Could not resolve host '{hostname}': {exc}",
            http_status=400,
            details={"reason": "dns_resolution_failed", "hostname": hostname},
        ) from exc

    if not addrinfo:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"Host '{hostname}' resolved to no IP addresses.",
            http_status=400,
            details={"reason": "no_dns_records", "hostname": hostname},
        )

    for res in addrinfo:
        sockaddr = res[4]
        ip_str = sockaddr[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if is_ip_blocked(ip_obj):
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Access to private or local network address ({ip_str}) is forbidden.",
                http_status=400,
                details={"reason": "ssrf_protection_blocked", "hostname": hostname, "ip": ip_str},
            )

    return parsed


async def stream_url_to_temp(
    url: str,
    media_root: Path,
    *,
    max_upload_bytes: int,
    chunk_bytes: int = 65_536,
    max_redirects: int = 3,
) -> StagedUpload:
    """Download a remote media URL into a bounded `0o600` temp file with incremental SHA-256 and SSRF checks."""
    current_url = url.strip()
    client_timeout = httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0)

    for _ in range(max_redirects + 1):
        validate_url_for_intake(current_url)
        transport = SSRFSafeTransport(verify=True)
        async with httpx.AsyncClient(
            transport=transport, timeout=client_timeout, follow_redirects=False
        ) as client:
            try:
                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location")
                        if not loc:
                            raise AppError(
                                ErrorCode.INVALID_REQUEST,
                                "Redirect response missing Location header.",
                                http_status=400,
                                details={"reason": "invalid_redirect"},
                            )
                        current_url = urllib.parse.urljoin(current_url, loc)
                        continue

                    if resp.status_code != 200:
                        raise AppError(
                            ErrorCode.INVALID_REQUEST,
                            f"Remote server returned HTTP {resp.status_code}.",
                            http_status=400,
                            details={
                                "status_code": resp.status_code,
                                "reason": "remote_http_error",
                            },
                        )

                    cl_header = resp.headers.get("content-length")
                    if cl_header:
                        try:
                            declared_len = int(cl_header.strip())
                            if declared_len > max_upload_bytes:
                                raise AppError(
                                    ErrorCode.FILE_TOO_LARGE,
                                    f"Remote media exceeds maximum allowed size of {max_upload_bytes} bytes.",
                                    http_status=413,
                                    details={
                                        "max_upload_bytes": max_upload_bytes,
                                        "content_length": declared_len,
                                    },
                                )
                        except ValueError:
                            pass

                    tmp_dir = _ensure_safe_dir(media_root, "tmp")
                    temp_path = tmp_dir / f".url.{os.getpid()}.{uuid.uuid4().hex}.tmp"
                    digest = hashlib.sha256()
                    total_bytes = 0
                    succeeded = False

                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                    fd = os.open(str(temp_path), flags, 0o600)
                    try:
                        st = os.fstat(fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise AppError(
                                ErrorCode.STORAGE_ERROR,
                                "Temporary upload file is not a regular file.",
                                http_status=500,
                                details={"reason": "unsafe_temp_file"},
                            )
                        with os.fdopen(fd, "wb", closefd=False) as fh:
                            async for chunk in resp.aiter_bytes(chunk_bytes):
                                if not chunk:
                                    continue
                                total_bytes += len(chunk)
                                if total_bytes > max_upload_bytes:
                                    raise AppError(
                                        ErrorCode.FILE_TOO_LARGE,
                                        f"Remote media exceeds maximum allowed size of {max_upload_bytes} bytes.",
                                        http_status=413,
                                        details={"max_upload_bytes": max_upload_bytes},
                                    )
                                fh.write(chunk)
                                digest.update(chunk)
                            if total_bytes == 0:
                                raise AppError(
                                    ErrorCode.INVALID_MEDIA_FORMAT,
                                    "Remote media file is empty.",
                                    http_status=400,
                                    details={"reason": "empty_file"},
                                )
                            fh.flush()
                        os.fsync(fd)
                        succeeded = True
                    finally:
                        os.close(fd)
                        if not succeeded:
                            with suppress(OSError):
                                temp_path.unlink()

                    return StagedUpload(
                        temp_path=temp_path,
                        sha256=digest.hexdigest(),
                        size_bytes=total_bytes,
                    )
            except httpx.TimeoutException as exc:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Connection timed out while fetching media URL: {exc}",
                    http_status=408,
                    details={"reason": "url_fetch_timeout"},
                ) from exc
            except httpx.RequestError as exc:
                msg = str(exc)
                reason = (
                    "ssrf_protection_blocked" if "forbidden" in msg.lower() else "url_fetch_failed"
                )
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Failed to fetch media from URL: {exc}",
                    http_status=400,
                    details={"reason": reason},
                ) from exc

    raise AppError(
        ErrorCode.INVALID_REQUEST,
        f"Too many redirects (exceeded limit of {max_redirects}).",
        http_status=400,
        details={"reason": "too_many_redirects"},
    )


def promote_temp_media_file(
    temp_path: Path,
    media_root: Path,
    *,
    subdir: str,
    server_filename: str,
    expected_sha256: str | None = None,
) -> Path:
    """Atomically promote a staged temp media file into `media_root / subdir / server_filename`.

    Uses atomic no-clobber filesystem operations (`os.link`).
    Never overwrites an existing destination; safely reuses existing destination only when
    content matches expected hash.
    Rejects traversal, symlinks, and directory targets; fsyncs file and parent directory.
    """
    if (
        not server_filename
        or "/" in server_filename
        or "\\" in server_filename
        or ".." in server_filename
        or "\x00" in server_filename
    ):
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "Invalid server-generated media filename.",
            http_status=400,
            details={"reason": "invalid_server_filename"},
        )

    # 1. Verify temporary source file is safe, regular, and inside designated tmp directory
    tmp_dir = _ensure_safe_dir(media_root, "tmp")
    try:
        temp_path.resolve().relative_to(tmp_dir.resolve())
    except ValueError as exc:
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Temporary media file escapes temporary directory.",
            http_status=500,
            details={"reason": "unsafe_temp_file"},
        ) from exc

    if not os.path.lexists(temp_path):
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Temporary media file does not exist.",
            http_status=500,
            details={"reason": "temp_file_missing"},
        )

    temp_st = os.lstat(temp_path)
    if stat.S_ISLNK(temp_st.st_mode) or not stat.S_ISREG(temp_st.st_mode):
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Temporary media file must be a regular non-symlink file.",
            http_status=500,
            details={"reason": "unsafe_temp_file"},
        )

    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        temp_fd = os.open(str(temp_path), open_flags)
    except OSError as exc:
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Temporary media file cannot be opened safely.",
            http_status=500,
            details={"reason": "unsafe_temp_file"},
        ) from exc
    try:
        if not stat.S_ISREG(os.fstat(temp_fd).st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Temporary media file descriptor is not regular.",
                http_status=500,
                details={"reason": "unsafe_temp_file"},
            )
        # 2. Verify temporary source content hash
        digest = hashlib.sha256()
        with os.fdopen(temp_fd, "rb", closefd=False) as fh:
            while chunk := fh.read(65_536):
                digest.update(chunk)
        temp_hash = digest.hexdigest()
        if expected_sha256 is not None and temp_hash != expected_sha256:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Temporary media file content hash mismatch.",
                http_status=500,
                details={
                    "reason": "temp_file_hash_mismatch",
                    "expected_sha256": expected_sha256,
                    "actual_sha256": temp_hash,
                },
            )
        exp_hash = temp_hash
    finally:
        os.close(temp_fd)

    # 3. Create and verify destination directory safely
    dest_dir = _ensure_safe_dir(media_root, subdir)
    dest_path = dest_dir / server_filename
    try:
        dest_path.resolve().relative_to(dest_dir.resolve())
    except ValueError as exc:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "Destination media path escapes storage root.",
            http_status=400,
            details={"reason": "path_traversal_blocked"},
        ) from exc

    if os.path.lexists(dest_path):
        dest_st = os.lstat(dest_path)
        if stat.S_ISLNK(dest_st.st_mode):
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                "Destination media path must not be a symlink.",
                http_status=400,
                details={"reason": "path_traversal_blocked"},
            )
        if stat.S_ISDIR(dest_st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Destination media path is not a safe regular file location.",
                http_status=500,
                details={"reason": "unsafe_media_destination"},
            )

    # 4. Atomic no-clobber promotion via os.link()
    link_kwargs = (
        {"follow_symlinks": False}
        if os.link in getattr(os, "supports_follow_symlinks", set())
        else {}
    )

    try:
        os.link(str(temp_path), str(dest_path), **link_kwargs)
        # 5. Open destination descriptor with O_NOFOLLOW
        dest_fd = os.open(str(dest_path), open_flags)
        try:
            # 6. Verify opened descriptor refers to a regular file
            dest_st = os.fstat(dest_fd)
            if not stat.S_ISREG(dest_st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Destination media file descriptor is not regular.",
                    http_status=500,
                    details={"reason": "unsafe_media_destination"},
                )
            # 7. Verify promoted file's expected content
            dest_digest = hashlib.sha256()
            with os.fdopen(dest_fd, "rb", closefd=False) as fh:
                while chunk := fh.read(65_536):
                    dest_digest.update(chunk)
            if dest_digest.hexdigest() != exp_hash:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Promoted destination file content hash mismatch.",
                    http_status=500,
                    details={"reason": "media_sha256_mismatch"},
                )
            # 8. Call fsync() on destination file (genuine I/O errors propagate)
            os.fsync(dest_fd)
        finally:
            os.close(dest_fd)

        # 9. Call fsync() on destination directory
        _fsync_dir(dest_dir)

        # 10. Success: clean up temporary file
        with suppress(OSError):
            temp_path.unlink()
        return dest_path

    except FileExistsError:
        # Destination already exists concurrently or from a previous run
        dest_st = os.lstat(dest_path)
        if stat.S_ISLNK(dest_st.st_mode):
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                "Destination media path must not be a symlink.",
                http_status=400,
                details={"reason": "path_traversal_blocked"},
            )
        if not stat.S_ISREG(dest_st.st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Destination media path is not a safe regular file location.",
                http_status=500,
                details={"reason": "unsafe_media_destination"},
            )

        dest_fd = os.open(str(dest_path), open_flags)
        try:
            dest_st = os.fstat(dest_fd)
            if not stat.S_ISREG(dest_st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Destination media path is not a safe regular file location.",
                    http_status=500,
                    details={"reason": "unsafe_media_destination"},
                )
            dest_digest = hashlib.sha256()
            with os.fdopen(dest_fd, "rb", closefd=False) as fh:
                while chunk := fh.read(65_536):
                    dest_digest.update(chunk)
            existing_hash = dest_digest.hexdigest()
            if existing_hash != exp_hash:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Destination media file already exists with conflicting content.",
                    http_status=500,
                    details={
                        "reason": "conflicting_existing_media_content",
                        "expected_sha256": exp_hash,
                        "existing_sha256": existing_hash,
                    },
                )
            # Content matches: enforce durability before reporting success
            os.fsync(dest_fd)
        finally:
            os.close(dest_fd)

        _fsync_dir(dest_dir)
        with suppress(OSError):
            temp_path.unlink()
        return dest_path
