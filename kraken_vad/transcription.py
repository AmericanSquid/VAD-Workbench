from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .models import SCHEMA_VERSION, RawSegment, SpeechSegment
from .util import write_json, write_jsonl


def build_transcription_regions(
    detector_segments: dict[str, list[SpeechSegment]],
    duration_seconds: float,
    config: dict[str, Any],
) -> list[RawSegment]:
    """Build bounded regions from detector activity instead of loading an hour at once."""
    preferred = [str(name).lower() for name in config.get("candidate_detectors", [])]
    selected = [name for name in preferred if name in detector_segments]
    if not selected:
        selected = list(detector_segments)

    padding = max(0.0, float(config.get("region_padding_seconds", 0.75)))
    merge_gap = max(0.0, float(config.get("merge_gap_seconds", 0.75)))
    maximum = max(1.0, min(30.0, float(config.get("max_region_seconds", 28.0))))
    ranges = sorted(
        (
            max(0.0, segment.start - padding),
            min(duration_seconds, segment.end + padding),
        )
        for name in selected
        for segment in detector_segments[name]
        if segment.end > segment.start
    )
    if not ranges:
        return []

    merged: list[list[float]] = []
    for start, end in ranges:
        if not merged or start > merged[-1][1] + merge_gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    regions: list[RawSegment] = []
    for start, end in merged:
        cursor = start
        while cursor < end - 1e-9:
            region_end = min(end, cursor + maximum)
            regions.append(
                RawSegment(
                    start=cursor,
                    end=region_end,
                    metadata={"candidate_detectors": selected},
                )
            )
            cursor = region_end
    return regions


def run_whisper_worker(
    python_executable: str,
    pcm_path: Path,
    sample_rate: int,
    total_samples: int,
    regions: list[RawSegment],
    config: dict[str, Any],
    recording_name: str,
    progress: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()
    if not regions:
        return {
            "schema_version": SCHEMA_VERSION,
            "engine": "openai_whisper",
            "status": "ok",
            "runtime_seconds": 0.0,
            "model": config.get("model", "turbo"),
            "language": config.get("language", "en"),
            "checked_regions": [],
            "segments": [],
            "evidence_segment_count": 0,
            "text": "",
            "note": "No detector activity regions were available to transcribe.",
        }

    result_payload: dict[str, Any] | None = None
    error_payload: str | None = None
    project_root = Path(__file__).resolve().parent.parent
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    with tempfile.TemporaryDirectory(prefix="kraken-whisper-") as temp_dir:
        regions_path = Path(temp_dir) / "regions.json"
        write_json(regions_path, [region.to_dict() for region in regions])
        command = [
            python_executable,
            "-m",
            "kraken_vad.whisper_worker",
            "--pcm",
            str(pcm_path),
            "--sample-rate",
            str(sample_rate),
            "--total-samples",
            str(total_samples),
            "--regions-json",
            str(regions_path),
            "--config-json",
            json.dumps(config, separators=(",", ":")),
        ]
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stderr_file:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=project_root,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                return _error_result(config, started, f"Could not start Whisper: {exc}")
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    cleaned = line.strip()
                    if not cleaned:
                        continue
                    try:
                        event = json.loads(cleaned)
                    except json.JSONDecodeError:
                        _emit(progress, "worker_log", cleaned[-500:], recording_name)
                        continue
                    event_type = event.get("type")
                    if event_type == "status":
                        _emit(
                            progress,
                            "status",
                            f"whisper: {event.get('message', '')}",
                            recording_name,
                            detector="whisper",
                        )
                    elif event_type == "heartbeat":
                        _emit(
                            progress,
                            "heartbeat",
                            f"whisper: still working ({float(event.get('elapsed_seconds', 0)):.0f}s elapsed)",
                            recording_name,
                            detector="whisper",
                        )
                    elif event_type == "progress":
                        _emit(
                            progress,
                            "transcription_progress",
                            f"whisper: region {event['region_index']}/{event['region_count']}",
                            recording_name,
                            detector="whisper",
                            current=int(event["region_index"]),
                            total=int(event["region_count"]),
                        )
                    elif event_type == "result":
                        result_payload = event["result"]
                    elif event_type == "error":
                        error_payload = str(event.get("error", "Whisper worker error"))
                return_code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            stderr_file.seek(0)
            stderr_text = stderr_file.read()

    if return_code != 0 or result_payload is None:
        detail = error_payload or f"Whisper worker exited with status {return_code}"
        if stderr_text.strip():
            detail += "\n" + stderr_text.strip()[-4000:]
        return _error_result(config, started, detail)
    result_payload["runtime_seconds"] = round(time.monotonic() - started, 3)
    result_payload["python_executable"] = python_executable
    return result_payload


def write_transcript_outputs(output_directory: Path, result: dict[str, Any]) -> None:
    write_json(output_directory / "transcript.json", result)
    write_jsonl(
        output_directory / "transcript.jsonl",
        (
            {"schema_version": SCHEMA_VERSION, **segment}
            for segment in result.get("segments", [])
        ),
    )


def transcript_raw_segments(
    result: dict[str, Any], evidence_only: bool = False
) -> list[RawSegment]:
    values = (
        result.get("segments", [])
        if evidence_only
        else result.get("checked_regions", [])
    )
    if evidence_only:
        values = [item for item in values if item.get("word_evidence")]
    return [
        RawSegment(
            start=float(item["start_offset_seconds"]),
            end=float(item["end_offset_seconds"]),
            confidence=None,
            metadata={"source": "openai_whisper"},
        )
        for item in values
        if float(item.get("end_offset_seconds", 0))
        > float(item.get("start_offset_seconds", 0))
    ]


def _error_result(
    config: dict[str, Any], started: float, detail: str
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "engine": "openai_whisper",
        "status": "error",
        "runtime_seconds": round(time.monotonic() - started, 3),
        "model": config.get("model", "turbo"),
        "language": config.get("language", "en"),
        "checked_regions": [],
        "segments": [],
        "evidence_segment_count": 0,
        "text": "",
        "error": detail,
    }


def _emit(
    callback: Any,
    kind: str,
    message: str,
    recording: str | None = None,
    detector: str | None = None,
    current: int | None = None,
    total: int | None = None,
) -> None:
    if callback:
        from .models import ProgressEvent

        callback(
            ProgressEvent(
                kind=kind,
                message=message,
                recording=recording,
                detector=detector,
                current=current,
                total=total,
            )
        )
