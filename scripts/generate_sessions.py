"""Generate 17 assessment YAML session files in test_packs/assessment/."""

from __future__ import annotations

from pathlib import Path

import yaml

sessions_dir = Path("test_packs/assessment")
sessions_dir.mkdir(parents=True, exist_ok=True)

sessions = [
    {
        "session_id": "session_01_cut_range_first_seconds",
        "description": "Cut first 2 seconds from a 5-second video and render the output",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut first 2s",
                "expected_status": "applied",
                "expected_operations": ["CUT_RANGE"],
                "render": True,
            }
        ],
    },
    {
        "session_id": "session_02_cut_range_last_seconds",
        "description": "Cut the last 1.5 seconds from a 5-second video",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut last 1.5s",
                "expected_status": "applied",
                "expected_operations": ["CUT_RANGE"],
            }
        ],
    },
    {
        "session_id": "session_03_cut_range_middle_interval",
        "description": "Cut middle interval from 1s to 2.5s",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut from 1s to 2.5s",
                "expected_status": "applied",
                "expected_operations": ["CUT_RANGE"],
            }
        ],
    },
    {
        "session_id": "session_04_keep_only_range",
        "description": "Keep only presentation interval between 1s and 3s",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "keep only 1s to 3s",
                "expected_status": "applied",
                "expected_operations": ["KEEP_ONLY_RANGE"],
            }
        ],
    },
    {
        "session_id": "session_05_set_speed_multiplier",
        "description": "Double video playback speed and render output",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "speed up 2x",
                "expected_status": "applied",
                "expected_operations": ["SET_SPEED"],
                "render": True,
            }
        ],
    },
    {
        "session_id": "session_06_mute_words_clarification_continuation",
        "description": "Under-specified mute target word triggers clarification then resolves via continuation",
        "source": {"duration_frames": 150, "fps_num": 30},
        "transcript": {
            "version": 1,
            "stt_provider": "mock",
            "words": [
                {"word_id": "w_001", "text": "hello", "start_frame": 0, "end_frame": 15},
                {"word_id": "w_002", "text": "world", "start_frame": 15, "end_frame": 30},
                {"word_id": "w_003", "text": "hello", "start_frame": 45, "end_frame": 60},
            ],
        },
        "steps": [
            {
                "instruction": "mute word hello",
                "expected_status": "needs_clarification",
            },
            {
                "instruction": "mute word hello",
                "clarification_response": "All occurrences",
                "expected_status": "applied",
                "expected_operations": ["MUTE_WORDS"],
            },
        ],
    },
    {
        "session_id": "session_07_bleep_words",
        "description": "Censor specific word with audio bleep tone at 1000 Hz",
        "source": {"duration_frames": 150, "fps_num": 30},
        "transcript": {
            "version": 1,
            "stt_provider": "mock",
            "words": [
                {"word_id": "w_001", "text": "this", "start_frame": 0, "end_frame": 15},
                {"word_id": "w_002", "text": "secret", "start_frame": 15, "end_frame": 35},
            ],
        },
        "steps": [
            {
                "instruction": "bleep word secret at 1000 hz",
                "expected_status": "applied",
                "expected_operations": ["BLEEP_WORDS"],
            }
        ],
    },
    {
        "session_id": "session_08_remove_fillers_with_snapshot",
        "description": "Evidence-backed filler word removal using verified analysis snapshot",
        "source": {"duration_frames": 150, "fps_num": 30},
        "transcript": {
            "version": 1,
            "stt_provider": "mock",
            "words": [
                {"word_id": "w_001", "text": "start", "start_frame": 0, "end_frame": 20},
                {"word_id": "w_002", "text": "um", "start_frame": 20, "end_frame": 40},
                {"word_id": "w_003", "text": "finish", "start_frame": 40, "end_frame": 60},
            ],
        },
        "snapshot": {
            "snapshot_id": "snap_fillers_01",
            "filler_word_ids": ["w_002"],
        },
        "steps": [
            {
                "instruction": "remove fillers",
                "analysis_snapshot_id": "snap_fillers_01",
                "expected_status": "applied",
                "expected_operations": ["REMOVE_FILLERS"],
            }
        ],
    },
    {
        "session_id": "session_09_remove_silences_with_snapshot",
        "description": "Evidence-backed silence interval deletion using verified snapshot",
        "source": {"duration_frames": 150, "fps_num": 30},
        "snapshot": {
            "snapshot_id": "snap_silences_01",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        "steps": [
            {
                "instruction": "remove pauses",
                "analysis_snapshot_id": "snap_silences_01",
                "expected_status": "applied",
                "expected_operations": ["REMOVE_SILENCES"],
            }
        ],
    },
    {
        "session_id": "session_10_add_caption",
        "description": "Add text caption with explicit time interval",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "add caption 'Welcome to IncuBrix' from 0s to 2s",
                "expected_status": "applied",
                "expected_operations": ["ADD_CAPTION"],
            }
        ],
    },
    {
        "session_id": "session_11_update_caption",
        "description": "Insert caption then update its text on active history branch",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "add caption 'Initial Title' from 0s to 2s",
                "expected_status": "applied",
                "expected_operations": ["ADD_CAPTION"],
            },
            {
                "instruction": "update caption: 'Updated Title Text'",
                "expected_status": "applied",
                "expected_operations": ["UPDATE_CAPTION"],
            },
        ],
    },
    {
        "session_id": "session_12_add_bgm_ducking",
        "description": "Attach background music with audio ducking and volume adjustment",
        "source": {"duration_frames": 150, "fps_num": 30},
        "snapshot": {
            "snapshot_id": "snap_bgm_01",
            "available_bgm_asset_ids": ["bgm_track_ambient"],
        },
        "steps": [
            {
                "instruction": "add bgm bgm_track_ambient",
                "analysis_snapshot_id": "snap_bgm_01",
                "expected_status": "applied",
                "expected_operations": ["ADD_BGM_DUCKING"],
            }
        ],
    },
    {
        "session_id": "session_13_multi_turn_history_undo_redo",
        "description": "Multi-turn editing sequence with undo and redo history branch navigation",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut first 1s",
                "expected_status": "applied",
                "expected_operations": ["CUT_RANGE"],
            },
            {
                "instruction": "speed up 1.5x",
                "expected_status": "applied",
                "expected_operations": ["SET_SPEED"],
            },
            {
                "instruction": "undo",
                "expected_status": "applied",
                "expected_operations": ["UNDO"],
            },
            {
                "instruction": "redo",
                "expected_status": "applied",
                "expected_operations": ["REDO"],
            },
        ],
    },
    {
        "session_id": "session_14_rejected_unsupported_prompt",
        "description": "Unsupported natural language instruction is safely rejected without mutating timeline",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "generate 3D photorealistic dragon flying",
                "expected_status": "rejected",
                "expected_rejection_code": "INVALID_REQUEST",
            }
        ],
    },
    {
        "session_id": "session_15_rejected_invalid_time_range",
        "description": "Out-of-bounds cut interval beyond total video duration is rejected",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut from 20s to 30s",
                "expected_status": "rejected",
                "expected_rejection_code": "INVALID_TIME_RANGE",
            }
        ],
    },
    {
        "session_id": "session_16_rejected_missing_snapshot",
        "description": "Evidence-requiring filler removal without analysis snapshot is rejected safely",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "remove fillers",
                "expected_status": "rejected",
                "expected_rejection_code": "IMPOSSIBLE_OPERATION",
            }
        ],
    },
    {
        "session_id": "session_17_conflict_stale_timeline_hash",
        "description": "Operation submitted with mismatched expected_timeline_hash returns HTTP 409 conflict",
        "source": {"duration_frames": 150, "fps_num": 30},
        "steps": [
            {
                "instruction": "cut first 1s",
                "expected_timeline_hash": "0" * 64,
                "expected_status": "409",
            }
        ],
    },
]

for p in sessions_dir.glob("*.yaml"):
    p.unlink()

for idx, s in enumerate(sessions, 1):
    sid = s["session_id"].removeprefix("session_")
    fpath = sessions_dir / f"{sid}.yaml"
    fpath.write_text(yaml.dump(s, sort_keys=False, allow_unicode=True), encoding="utf-8")

print(f"Created {len(sessions)} assessment YAML files in {sessions_dir}")
