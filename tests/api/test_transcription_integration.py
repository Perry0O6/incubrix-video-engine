"""Integration, persistence, history-integrity, and HTTP route tests for M8.1."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from api.app import create_app
from api.config import APISettings
from api.media import (
    AudioStreamMetadata,
    DeterministicMockProvider,
    FileSystemMediaRegistry,
    MediaInspectionResult,
    NormalizationResult,
    PreparedAudio,
    RawWordTiming,
    VideoStreamMetadata,
    stream_upload_to_temp,
)
from api.schemas import (
    CreateProjectRequest,
    OpType,
    SubmitOperationsRequest,
    TranscribeMediaRequest,
)
from api.services.media_intake import MediaIntakeService
from api.services.projects import ProjectTimelineService
from api.services.transcription import TranscriptionService
from api.storage import FileSystemProjectStore
from shared.canonical import compute_timeline_hash
from shared.contracts import AppError, ErrorCode, PositiveRational
from timeline.history import build_genesis_state


class _FakeUpload:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._off = 0

    async def read(self, size: int = -1) -> bytes:
        if self._off >= len(self._data):
            return b""
        chunk = self._data[self._off : self._off + (size if size > 0 else len(self._data))]
        self._off += len(chunk)
        return chunk


def _inspection(*, is_vfr: bool, has_audio: bool = True, frames: int = 30) -> MediaInspectionResult:
    audio = (
        AudioStreamMetadata(
            stream_index=1,
            codec_name="aac",
            sample_rate=48_000,
            channels=2,
            time_base=Fraction(1, 48_000),
            duration_seconds=Fraction(frames * 1600, 48_000),
            duration_samples_metadata=frames * 1600,
            start_time_seconds=Fraction(0, 1),
        )
        if has_audio
        else None
    )
    return MediaInspectionResult(
        format_name="mov,mp4",
        container_duration_seconds=Fraction(frames, 30),
        video=VideoStreamMetadata(
            stream_index=0,
            video_ordinal=0,
            codec_name="h264",
            width=128,
            height=64,
            r_frame_rate=Fraction(30, 1),
            avg_frame_rate=Fraction(30, 1),
            time_base=Fraction(1, 15360),
            duration_seconds=Fraction(frames, 30),
            start_time_seconds=Fraction(0, 1),
            nb_frames_header=frames,
            pix_fmt="yuv420p",
            rotation_degrees=0,
        ),
        audio=audio,
        frame_count=frames,
        first_frame_pts_seconds=Fraction(0, 1),
        is_vfr=is_vfr,
        nominal_fps=PositiveRational(num=30, den=1),
        cfr_classification_reason="vfr_cadence_detected" if is_vfr else "verified_cfr_timestamps",
    )


class _StubInspector:
    def __init__(self, res: MediaInspectionResult) -> None:
        self._res = res

    def inspect(self, _path: Path) -> MediaInspectionResult:
        return self._res


class _StubNormalizer:
    def __init__(self, norm_bytes: bytes = b"norm-cfr", frames: int = 41) -> None:
        self._bytes = norm_bytes
        self._frames = frames

    def normalize(
        self, _in: Path, _insp: MediaInspectionResult, *, media_root: Path
    ) -> NormalizationResult:
        tmp = media_root / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        p = tmp / ".stub_norm.mp4"
        p.write_bytes(self._bytes)
        return NormalizationResult(
            temp_path=p,
            normalized_sha256=hashlib.sha256(self._bytes).hexdigest(),
            target_fps=PositiveRational(num=30, den=1),
            inspection=_inspection(is_vfr=False, frames=self._frames),
            expected_audio_samples=self._frames * 1600,
        )


class _RecordingAudioPreparer:
    """Stub AudioPreparer recording exact media_path passed by TranscriptionService."""

    def __init__(self) -> None:
        self.received_paths: list[Path] = []

    @contextmanager
    def prepare_for_transcription(
        self, media_path: Path, *, source: Any, media_root: Path
    ) -> Iterator[PreparedAudio]:
        if not source.has_audio:
            raise AppError(
                ErrorCode.NO_AUDIO_STREAM,
                "No audio stream.",
                http_status=400,
                details={"reason": "no_audio_stream"},
            )
        self.received_paths.append(media_path)
        wav = media_root / "tmp" / ".stub.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        wav.write_bytes(b"RIFF" + b"\x00" * 64)
        try:
            yield PreparedAudio(
                wav_path=wav,
                sample_rate=16_000,
                channels=1,
                inspection=_inspection(is_vfr=False, frames=source.duration_frames),
            )
        finally:
            wav.unlink(missing_ok=True)


def _setup_stack(
    tmp_path: Path,
    *,
    is_vfr: bool = False,
    has_audio: bool = True,
    provider: Any = None,
) -> tuple[
    MediaIntakeService,
    TranscriptionService,
    ProjectTimelineService,
    FileSystemMediaRegistry,
    FileSystemProjectStore,
    _RecordingAudioPreparer,
    APISettings,
]:
    settings = APISettings(environment="test", storage_dir=tmp_path / "storage")
    registry = FileSystemMediaRegistry(settings.effective_media_root)
    p_store = FileSystemProjectStore(settings.storage_dir)
    p_svc = ProjectTimelineService(p_store)
    insp = _StubInspector(_inspection(is_vfr=is_vfr, has_audio=has_audio))
    norm = _StubNormalizer()
    intake = MediaIntakeService(
        settings,
        registry=registry,
        inspector=insp,  # type: ignore[arg-type]
        normalizer=norm,  # type: ignore[arg-type]
        project_store=p_store,
        project_service=p_svc,
    )
    preparer = _RecordingAudioPreparer()
    stt = provider or DeterministicMockProvider()
    tx_svc = TranscriptionService(
        settings,
        registry=registry,
        audio_preparer=preparer,  # type: ignore[arg-type]
        provider=stt,
        project_store=p_store,
        project_service=p_svc,
    )
    return intake, tx_svc, p_svc, registry, p_store, preparer, settings


def _ingest(intake: MediaIntakeService, settings: APISettings, project_id: str, data: bytes) -> str:
    staged = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(data), settings.effective_media_root, max_upload_bytes=8192
        )
    )
    return intake.intake_staged_upload(project_id=project_id, staged=staged).media_id


# -------------------------------------------------------------------------
# CFR, VFR Normalized Alignment & Restart Persistence
# -------------------------------------------------------------------------
def test_cfr_transcription_persists_v1_and_survives_restart(tmp_path: Path) -> None:
    intake, tx_svc, p_svc, _, _, preparer, settings = _setup_stack(tmp_path, is_vfr=False)
    media_id = _ingest(intake, settings, "proj_tx_cfr", b"cfr-bytes")

    res = tx_svc.transcribe_project_media("proj_tx_cfr", TranscribeMediaRequest(media_id=media_id))
    assert res.transcript_version == 1
    assert res.provider_mode == "mock"
    assert res.word_count == 2
    assert len(preparer.received_paths) == 1
    assert "originals" in str(preparer.received_paths[0])

    # Verify genesis projection word_ids and timeline_hash match build_genesis_state
    state = p_svc.get_timeline("proj_tx_cfr")
    assert state.projection.segments[0].word_ids == ["w_000001", "w_000002"]
    assert state.timeline_hash == compute_timeline_hash(state)
    assert state.timeline_hash == build_genesis_state(state).timeline_hash

    # Simulate application restart with fresh ProjectStore
    reloaded = FileSystemProjectStore(settings.storage_dir).get("proj_tx_cfr")
    assert reloaded is not None
    assert reloaded.transcript_versions[0].stt_provider == "mock"
    assert [w.text for w in reloaded.transcript_versions[0].words] == ["Hello", "world"]


def test_vfr_transcription_uses_normalized_media_and_preserves_original_hash(
    tmp_path: Path,
) -> None:
    intake, tx_svc, p_svc, _, _, preparer, settings = _setup_stack(tmp_path, is_vfr=True)
    orig_bytes = b"vfr-original-source"
    media_id = _ingest(intake, settings, "proj_tx_vfr", orig_bytes)

    res = tx_svc.transcribe_project_media("proj_tx_vfr", TranscribeMediaRequest(media_id=media_id))
    assert res.word_count == 2
    assert len(preparer.received_paths) == 1
    assert "normalized" in str(preparer.received_paths[0])

    state = p_svc.get_timeline("proj_tx_vfr")
    assert state.source.was_vfr is True
    assert state.source.sha256 == hashlib.sha256(orig_bytes).hexdigest()
    assert state.source.duration_frames == 41


# -------------------------------------------------------------------------
# History Integrity: Before Edits Allowed, After Edits Rejected (409)
# -------------------------------------------------------------------------
def test_transcription_before_edits_supports_subsequent_edit_undo_redo_restore(
    tmp_path: Path,
) -> None:
    intake, tx_svc, p_svc, _, _, _, settings = _setup_stack(tmp_path, is_vfr=False)
    media_id = _ingest(intake, settings, "proj_hist_ok", b"cfr-hist")

    tx_res = tx_svc.transcribe_project_media(
        "proj_hist_ok", TranscribeMediaRequest(media_id=media_id)
    )
    genesis_state = p_svc.get_timeline("proj_hist_ok")
    assert genesis_state.timeline_hash == compute_timeline_hash(genesis_state)
    genesis_hash = tx_res.timeline_hash
    assert genesis_hash == genesis_state.timeline_hash

    seg_id = genesis_state.projection.segments[0].segment_instance_id
    edit_res = p_svc.submit_operations(
        "proj_hist_ok",
        SubmitOperationsRequest(
            instruction_text="Trim first 5 frames",
            operations=[
                {
                    "op_id": "op_cut_1",
                    "op_type": OpType.CUT_RANGE,
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 5},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        ),
    )
    assert edit_res.after_duration_frames == 25
    assert edit_res.timeline_hash == compute_timeline_hash(edit_res.timeline)

    from api.schemas import RestoreEventRequest, UndoRedoRequest

    undo_res = p_svc.undo_timeline("proj_hist_ok", UndoRedoRequest(steps=1))
    assert undo_res.after_duration_frames == 30
    assert undo_res.timeline_hash == compute_timeline_hash(undo_res.timeline)
    assert undo_res.timeline.projection.segments[0].word_ids == ["w_000001", "w_000002"]

    redo_res = p_svc.redo_timeline("proj_hist_ok", UndoRedoRequest(steps=1))
    assert redo_res.timeline_hash == edit_res.timeline_hash
    assert redo_res.timeline_hash == compute_timeline_hash(redo_res.timeline)

    assert edit_res.event_id is not None
    restore_res = p_svc.restore_timeline(
        "proj_hist_ok", RestoreEventRequest(target_event_id=edit_res.event_id)
    )
    assert restore_res.timeline_hash == edit_res.timeline_hash
    assert restore_res.timeline_hash == compute_timeline_hash(restore_res.timeline)


def test_transcription_rejected_after_edits_even_after_undo(tmp_path: Path) -> None:
    intake, tx_svc, p_svc, _, _, _, settings = _setup_stack(tmp_path, is_vfr=False)
    media_id = _ingest(intake, settings, "proj_edited", b"cfr-edited")

    init_state = p_svc.get_timeline("proj_edited")
    seg_id = init_state.projection.segments[0].segment_instance_id
    p_svc.submit_operations(
        "proj_edited",
        SubmitOperationsRequest(
            instruction_text="Cut 5 frames",
            operations=[
                {
                    "op_id": "op_pre_tx",
                    "op_type": OpType.CUT_RANGE,
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 5},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        ),
    )

    with pytest.raises(AppError) as exc1:
        tx_svc.transcribe_project_media("proj_edited", TranscribeMediaRequest(media_id=media_id))
    assert exc1.value.http_status == 409
    assert exc1.value.detail.code == ErrorCode.VERSION_CONFLICT
    assert exc1.value.detail.details["reason"] == "project_already_edited"

    # Even after undoing back to cursor=-1, audit_events is non-empty -> still 409
    from api.schemas import UndoRedoRequest

    p_svc.undo_timeline("proj_edited", UndoRedoRequest(steps=1))
    with pytest.raises(AppError) as exc2:
        tx_svc.transcribe_project_media("proj_edited", TranscribeMediaRequest(media_id=media_id))
    assert exc2.value.http_status == 409
    assert exc2.value.detail.details["reason"] == "project_already_edited"


# -------------------------------------------------------------------------
# Failure Modes, Registry Guards & HTTP Route Idempotency
# -------------------------------------------------------------------------
def test_transcription_error_paths_and_no_partial_commit(tmp_path: Path) -> None:
    # 1. No audio stream -> 400 NO_AUDIO_STREAM
    intake_na, tx_na, _, _, _, _, cfg_na = _setup_stack(tmp_path / "na", has_audio=False)
    mid_na = _ingest(intake_na, cfg_na, "proj_no_audio", b"silent")
    with pytest.raises(AppError) as na_exc:
        tx_na.transcribe_project_media("proj_no_audio", TranscribeMediaRequest(media_id=mid_na))
    assert na_exc.value.http_status == 400
    assert na_exc.value.detail.code == ErrorCode.NO_AUDIO_STREAM

    # 2. Async mode -> 501; missing project -> 404; missing media -> 404; wrong project -> 409;
    #    staged media -> 409; hash mismatch -> 500; duplicate -> 409
    intake, tx_svc, _p_svc, registry, _, _, cfg = _setup_stack(tmp_path / "errs")
    mid1 = _ingest(intake, cfg, "proj_a", b"media-a")
    mid2 = _ingest(intake, cfg, "proj_b", b"media-b")

    with pytest.raises(AppError) as async_exc:
        tx_svc.transcribe_project_media(
            "proj_a", TranscribeMediaRequest(media_id=mid1, execution_mode="async")
        )
    assert async_exc.value.http_status == 501

    with pytest.raises(AppError) as p404:
        tx_svc.transcribe_project_media("proj_missing", TranscribeMediaRequest(media_id=mid1))
    assert p404.value.http_status == 404

    with pytest.raises(AppError) as m404:
        tx_svc.transcribe_project_media("proj_a", TranscribeMediaRequest(media_id="med_unknown_1"))
    assert m404.value.http_status == 404

    with pytest.raises(AppError) as wrong_proj:
        tx_svc.transcribe_project_media("proj_a", TranscribeMediaRequest(media_id=mid2))
    assert wrong_proj.value.http_status == 409
    assert wrong_proj.value.detail.details["reason"] == "media_project_mismatch"

    # Media not ready (staged)
    rec_a = registry.get(mid1)
    assert rec_a is not None
    mid_staged = "med_" + "s" * 24
    rec_staged = rec_a.model_copy(
        update={
            "media_id": mid_staged,
            "project_id": "proj_staged",
            "status": "staged",
            "source_media": rec_a.source_media.model_copy(update={"media_id": mid_staged}),
        }
    )
    registry.save(rec_staged)
    _p_svc.create_project(
        CreateProjectRequest(
            project_id="proj_staged",
            time_policy="original",
            source=rec_staged.source_media,
        )
    )
    with pytest.raises(AppError) as not_ready:
        tx_svc.transcribe_project_media("proj_staged", TranscribeMediaRequest(media_id=mid_staged))
    assert not_ready.value.http_status == 409
    assert not_ready.value.detail.details["reason"] == "media_not_ready"

    # Hash mismatch
    orig_path = cfg.effective_media_root / "originals" / f"{mid1}.mp4"
    orig_path.write_bytes(b"tampered")
    with pytest.raises(AppError) as h_exc:
        tx_svc.transcribe_project_media("proj_a", TranscribeMediaRequest(media_id=mid1))
    assert h_exc.value.http_status == 500
    assert h_exc.value.detail.code == ErrorCode.STORAGE_ERROR

    # Duplicate transcript rejected with 409
    tx_svc.transcribe_project_media("proj_b", TranscribeMediaRequest(media_id=mid2))
    with pytest.raises(AppError) as dup_exc:
        tx_svc.transcribe_project_media("proj_b", TranscribeMediaRequest(media_id=mid2))
    assert dup_exc.value.http_status == 409
    assert dup_exc.value.detail.details["reason"] == "transcript_already_exists"

    # Failed provider leaves project untouched (untranscribed, words=[])
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AppError(
            ErrorCode.TRANSCRIPTION_FAILED,
            "Provider crashed.",
            http_status=500,
            details={"reason": "provider_processing_failed"},
        )

    intake_f, tx_f, p_svc_f, _, _, _, cfg_f = _setup_stack(
        tmp_path / "fail",
        provider=DeterministicMockProvider(handler=_boom),
    )
    mid_f = _ingest(intake_f, cfg_f, "proj_fail", b"media-fail")
    with pytest.raises(AppError):
        tx_f.transcribe_project_media("proj_fail", TranscribeMediaRequest(media_id=mid_f))
    untouched = p_svc_f.get_timeline("proj_fail")
    assert untouched.transcript_versions[0].stt_provider == "untranscribed"
    assert untouched.transcript_versions[0].words == []


def test_http_transcription_route_idempotency_and_no_path_leak(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
        require_idempotency_key=True,
    )
    app = create_app(
        settings,
        media_inspector=_StubInspector(_inspection(is_vfr=False)),
        media_normalizer=_StubNormalizer(),
        audio_preparer=_RecordingAudioPreparer(),
        transcription_provider=DeterministicMockProvider(
            words=[
                RawWordTiming(text="Test", start_seconds="0.0", end_seconds="0.4", confidence=0.95)
            ]
        ),
    )
    with TestClient(app) as client:
        r_in = client.post(
            "/api/v1/media/intake",
            data={"project_id": "proj_http_tx"},
            files={"file": ("clip.mp4", b"http-media-bytes", "video/mp4")},
            headers={"Idempotency-Key": "idem-in-1"},
        )
        assert r_in.status_code == 201
        media_id = r_in.json()["media_id"]

        r1 = client.post(
            "/api/v1/projects/proj_http_tx/transcript",
            json={"media_id": media_id, "language": "en"},
            headers={"Idempotency-Key": "idem-tx-1"},
        )
        assert r1.status_code == 201
        body1 = r1.json()
        assert body1["provider_mode"] == "mock"
        assert body1["transcript_version"] == 1
        assert body1["word_count"] == 1
        assert "originals" not in str(body1)

        # Idempotent replay returns exact cached response
        r2 = client.post(
            "/api/v1/projects/proj_http_tx/transcript",
            json={"media_id": media_id, "language": "en"},
            headers={"Idempotency-Key": "idem-tx-1"},
        )
        assert r2.status_code == 201
        assert r2.headers.get("Idempotency-Replayed") == "true"
        assert r2.json() == body1
