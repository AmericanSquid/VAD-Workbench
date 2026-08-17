from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from .util import KrakenVadError

CONFIG_SCHEMA_VERSION = "3.0"


# This dictionary is the single source of truth for both the CLI and TUI.  The
# checked-in example YAML mirrors it, but code does not depend on that file.
DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": CONFIG_SCHEMA_VERSION,
    "recordings": {
        "input": ".",
        "glob": "*.mp3",
        "recursive": False,
        "limit": None,
        "timezone": "America/New_York",
        "filename_time_format": "krakenrelay_%Y-%m-%d_%H%M",
        "filename_time_regex": None,
        "dst_fold": 0,
    },
    "output": {
        "directory": "./output-v3",
        "overwrite": False,
        "skip_existing": True,
        "audio_cache": True,
    },
    "journal": {
        "skip": False,
        "file": None,
        "unit": "krakenrelay.service",
        "patterns": None,
        "pre_roll_seconds": 5.0,
        "post_roll_seconds": 5.0,
        "outside_mode": "include",
        "manual_offset_seconds": 0.0,
        "auto_align": True,
        "alignment_search_seconds": 60.0,
        "alignment_step_ms": 100,
        # MEDIUM is reported as a suggestion. HIGH is the safe auto-apply default.
        "alignment_min_confidence": "HIGH",
    },
    "detectors": {
        # The first-run defaults reflect the useful results seen on Kraken FM audio.
        # Optional detectors remain one toggle/config edit away.
        "enabled": ["silero", "webrtc"],
        "python": {
            "silero": "./.venv-silero/bin/python",
            "webrtc": "./.venv-webrtc/bin/python",
            "pyannote": "./.venv-pyannote/bin/python",
            "nemo": "./.venv-nemo/bin/python",
            "ten": "./.venv-ten/bin/python",
            "rnnoise": "./.venv-rnnoise/bin/python",
        },
        "settings": {
            "silero": {
                "onnx": True,
                "threshold": 0.2,
                "min_speech_duration_ms": 100,
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 50,
                "emit_confidence": True,
            },
            "webrtc": {
                "aggressiveness": 2,
                "frame_ms": 20,
                "min_speech_duration_ms": 100,
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 50,
            },
            "pyannote": {
                "model": "pyannote/voice-activity-detection",
                "device": "auto",
                # Works around the PyTorch 2.6+ checkpoint default for the official
                # legacy pyannote checkpoint. Disable for non-official checkpoints.
                "allow_legacy_checkpoint_loading": True,
            },
            "nemo": {
                "model": "vad_multilingual_frame_marblenet",
                "device": "auto",
                "frame_seconds": 0.02,
                "onset": 0.15,
                "offset": 0.15,
                "pad_onset": 0.2,
                "pad_offset": 0.2,
                "min_duration_on": 0.2,
                "min_duration_off": 0.3,
            },
            "ten": {
                "hop_size": 256,
                "onset": 0.5,
                "offset": 0.4,
                "min_duration_on": 0.1,
                "min_duration_off": 0.2,
                "pad_onset": 0.03,
                "pad_offset": 0.05,
            },
            "rnnoise": {
                "onset": 0.5,
                "offset": 0.4,
                "min_duration_on": 0.1,
                "min_duration_off": 0.2,
                "pad_onset": 0.03,
                "pad_offset": 0.05,
            },
        },
    },
    "transcription": {
        "enabled": False,
        "python": "./.venv-whisper/bin/python",
        "model": "turbo",
        "language": "en",
        "device": "auto",
        "candidate_detectors": ["webrtc", "silero", "ten", "rnnoise", "pyannote"],
        "region_padding_seconds": 0.75,
        "merge_gap_seconds": 0.75,
        "max_region_seconds": 28.0,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "no_speech_probability_max": 0.6,
        "avg_logprob_min": -1.0,
        "minimum_text_characters": 2,
    },
    "analysis": {
        "chunk_seconds": 60.0,
        "chunk_overlap_seconds": 2.0,
        "merge_gap_seconds": 0.08,
        "timeline_frame_ms": 20,
        "pause_max_ms": 750,
    },
    "review": {
        "padding_seconds": 2.0,
        "max_clip_seconds": 20.0,
        "max_clips": 200,
        "short_burst_ms": 250,
        "long_pause_ms": 500,
        "confidence_margin": 0.08,
        "ambiguous_ending_spread_ms": 300,
    },
    "run": {"allow_partial": True},
}


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_CONFIG)


def resolve_config_path(requested: Path | None = None) -> Path:
    """Choose an explicit, environment, project, or per-user config path."""
    if requested is not None:
        return requested.expanduser().resolve()
    environment_path = os.getenv("KRAKEN_VAD_CONFIG")
    if environment_path:
        return Path(environment_path).expanduser().resolve()
    project_path = Path.cwd() / "kraken-vad.yaml"
    if project_path.is_file():
        return project_path.resolve()
    user_path = Path.home() / ".config" / "kraken-vad" / "config.yaml"
    if user_path.is_file():
        return user_path.resolve()
    # The TUI will create this file when a setting is changed or a run starts.
    return project_path.resolve()


def load_config(requested: Path | None = None) -> tuple[dict[str, Any], Path]:
    path = resolve_config_path(requested)
    config = default_config()
    if not path.exists():
        if requested is not None:
            raise KrakenVadError(f"Configuration file does not exist: {path}")
        return config, path
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise KrakenVadError(
            f"Could not read YAML configuration {path}: {exc}"
        ) from exc
    if payload is None:
        return config, path
    if not isinstance(payload, dict):
        raise KrakenVadError(f"Configuration {path} must contain a YAML mapping.")
    schema = str(payload.get("schema_version", CONFIG_SCHEMA_VERSION))
    if schema.split(".", 1)[0] != CONFIG_SCHEMA_VERSION.split(".", 1)[0]:
        raise KrakenVadError(
            f"Configuration {path} uses schema {schema}; this runner expects 3.x."
        )
    _deep_merge(config, payload)
    config["schema_version"] = CONFIG_SCHEMA_VERSION
    return config, path


def save_config(path: Path, config: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(config)
    payload["schema_version"] = CONFIG_SCHEMA_VERSION
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except (OSError, yaml.YAMLError) as exc:
        raise KrakenVadError(
            f"Could not save YAML configuration {path}: {exc}"
        ) from exc


def resolve_configured_path(value: Any, config_path: Path) -> Path | None:
    if value is None or not str(value).strip():
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _deep_merge(target: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
