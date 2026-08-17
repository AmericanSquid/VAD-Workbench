from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from .alignment import confidence_at_least, estimate_journal_alignment
from .audio import (
    CANONICAL_SAMPLE_RATE,
    build_pcm_cache,
    detect_energy_activity,
    probe_audio,
)
from .config import DEFAULT_CONFIG, resolve_configured_path, save_config
from .detectors import DETECTOR_NAMES, detector_sample_rate
from .journal import (
    apply_journal_timeline_offset,
    build_transmission_baseline,
    load_journal_entries,
    load_patterns,
)
from .labeling import generate_pseudo_labels
from .models import (
    SCHEMA_VERSION,
    AnalysisResult,
    DetectorRunResult,
    ProgressEvent,
    RawSegment,
    SpeechSegment,
    isoformat_millis,
)
from .review import generate_review_artifacts
from .summary import build_recording_summary, render_summary_text
from .timeline import iter_timeline_frames, write_combined_timeline
from .transcription import (
    build_transcription_regions,
    run_whisper_worker,
    transcript_raw_segments,
    write_transcript_outputs,
)
from .util import (
    KrakenVadError,
    load_json,
    parse_recording_start,
    safe_output_name,
    write_json,
    write_jsonl,
)

DEFAULT_DETECTOR_CONFIGS: dict[str, dict[str, Any]] = {
    name: dict(values)
    for name, values in DEFAULT_CONFIG["detectors"]["settings"].items()
}

DEFAULT_DETECTORS = list(DEFAULT_CONFIG["detectors"]["enabled"])


@dataclass(slots=True)
class AnalysisOptions:
    output_root: Path = Path("output")
    timezone: str = "America/New_York"
    filename_time_format: str = "krakenrelay_%Y-%m-%d_%H%M"
    filename_time_regex: str | None = None
    dst_fold: int = 0
    unit: str | None = "krakenrelay.service"
    detectors: list[str] = field(default_factory=lambda: list(DEFAULT_DETECTORS))
    detector_python: dict[str, str] = field(default_factory=dict)
    detector_configs: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            name: dict(config) for name, config in DEFAULT_DETECTOR_CONFIGS.items()
        }
    )
    chunk_seconds: float = 60.0
    chunk_overlap_seconds: float = 2.0
    merge_gap_seconds: float = 0.08
    timeline_frame_ms: int = 20
    pause_max_ms: int = 750
    skip_journal: bool = False
    journal_file: Path | None = None
    journal_patterns: Path | None = None
    journal_pre_roll_seconds: float = 5.0
    journal_post_roll_seconds: float = 5.0
    journal_outside_mode: str = "include"
    journal_offset_seconds: float = 0.0
    auto_align_journal: bool = True
    alignment_search_seconds: float = 60.0
    alignment_step_ms: int = 100
    alignment_min_confidence: str = "HIGH"
    review_padding_seconds: float = 2.0
    review_max_clip_seconds: float = 20.0
    max_review_clips: int = 200
    review_short_burst_ms: int = 250
    review_long_pause_ms: int = 500
    review_confidence_margin: float = 0.08
    ambiguous_ending_spread_ms: int = 300
    no_audio_cache: bool = False
    overwrite: bool = False
    skip_existing: bool = False
    allow_partial: bool = False
    transcription_enabled: bool = False
    transcription_python: str | None = None
    transcription_config: dict[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_CONFIG["transcription"])
    )
    effective_config: dict[str, Any] | None = None
    config_path: Path | None = None


ProgressCallback = Callable[[ProgressEvent], None]


def load_detector_configs(
    path: Path | None,
    base: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    source = base or DEFAULT_DETECTOR_CONFIGS
    configs = {name: dict(config) for name, config in source.items()}
    if path is None:
        return configs
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise KrakenVadError("--detector-config must contain a JSON object.")
    for name, values in payload.items():
        if name not in DETECTOR_NAMES:
            raise KrakenVadError(
                f"Unknown detector {name!r} in {path}; choose from {', '.join(DETECTOR_NAMES)}."
            )
        if not isinstance(values, dict):
            raise KrakenVadError(
                f"Detector configuration for {name} must be an object."
            )
        configs[name].update(values)
    return configs


def analysis_options_from_config(
    config: dict[str, Any], config_path: Path
) -> AnalysisOptions:
    """Convert the shared YAML structure into the runner's typed options."""
    recordings = config["recordings"]
    output = config["output"]
    journal = config["journal"]
    detectors = config["detectors"]
    analysis = config["analysis"]
    review = config["review"]
    transcription = dict(config["transcription"])

    detector_python: dict[str, str] = {}
    for name, value in detectors.get("python", {}).items():
        resolved = resolve_configured_path(value, config_path)
        if resolved is not None:
            detector_python[str(name).lower()] = str(resolved)
    transcription_path = resolve_configured_path(
        transcription.get("python"), config_path
    )
    transcription.pop("enabled", None)
    transcription.pop("python", None)

    configured_settings = {
        name: dict(values) for name, values in DEFAULT_DETECTOR_CONFIGS.items()
    }
    for name, values in detectors.get("settings", {}).items():
        if name not in DETECTOR_NAMES:
            raise KrakenVadError(
                f"Unknown detector {name!r} in {config_path}; choose from "
                f"{', '.join(DETECTOR_NAMES)}."
            )
        if not isinstance(values, dict):
            raise KrakenVadError(f"detectors.settings.{name} must be a mapping.")
        configured_settings[name].update(values)

    output_root = resolve_configured_path(output["directory"], config_path)
    journal_file = (
        None
        if bool(journal.get("skip"))
        else resolve_configured_path(journal.get("file"), config_path)
    )
    journal_patterns = resolve_configured_path(journal.get("patterns"), config_path)
    assert output_root is not None
    return AnalysisOptions(
        output_root=output_root,
        timezone=str(recordings["timezone"]),
        filename_time_format=str(recordings["filename_time_format"]),
        filename_time_regex=recordings.get("filename_time_regex") or None,
        dst_fold=int(recordings.get("dst_fold", 0)),
        unit=journal.get("unit") or None,
        detectors=[str(name).lower() for name in detectors.get("enabled", [])],
        detector_python=detector_python,
        detector_configs=configured_settings,
        chunk_seconds=float(analysis["chunk_seconds"]),
        chunk_overlap_seconds=float(analysis["chunk_overlap_seconds"]),
        merge_gap_seconds=float(analysis["merge_gap_seconds"]),
        timeline_frame_ms=int(analysis["timeline_frame_ms"]),
        pause_max_ms=int(analysis["pause_max_ms"]),
        skip_journal=bool(journal["skip"]),
        journal_file=journal_file,
        journal_patterns=journal_patterns,
        journal_pre_roll_seconds=float(journal["pre_roll_seconds"]),
        journal_post_roll_seconds=float(journal["post_roll_seconds"]),
        journal_outside_mode=str(journal["outside_mode"]),
        journal_offset_seconds=float(journal["manual_offset_seconds"]),
        auto_align_journal=bool(journal["auto_align"]),
        alignment_search_seconds=float(journal["alignment_search_seconds"]),
        alignment_step_ms=int(journal["alignment_step_ms"]),
        alignment_min_confidence=str(journal["alignment_min_confidence"]),
        review_padding_seconds=float(review["padding_seconds"]),
        review_max_clip_seconds=float(review["max_clip_seconds"]),
        max_review_clips=int(review["max_clips"]),
        review_short_burst_ms=int(review["short_burst_ms"]),
        review_long_pause_ms=int(review["long_pause_ms"]),
        review_confidence_margin=float(review["confidence_margin"]),
        ambiguous_ending_spread_ms=int(review["ambiguous_ending_spread_ms"]),
        no_audio_cache=not bool(output["audio_cache"]),
        overwrite=bool(output["overwrite"]),
        skip_existing=bool(output.get("skip_existing", False)),
        allow_partial=bool(config.get("run", {}).get("allow_partial", True)),
        transcription_enabled=bool(config["transcription"].get("enabled", False)),
        transcription_python=str(transcription_path) if transcription_path else None,
        transcription_config=transcription,
        effective_config=config,
        config_path=config_path,
    )


def discover_recordings(
    input_path: Path,
    pattern: str = "*.mp3",
    recursive: bool = False,
) -> list[Path]:
    if input_path.is_file():
        return [input_path.resolve()]
    if not input_path.exists():
        raise KrakenVadError(f"Input path does not exist: {input_path}")
    if not input_path.is_dir():
        raise KrakenVadError(
            f"Input path is neither a file nor a directory: {input_path}"
        )
    iterator = input_path.rglob(pattern) if recursive else input_path.glob(pattern)
    recordings = sorted(path.resolve() for path in iterator if path.is_file())
    if not recordings:
        scope = "recursively" if recursive else ""
        raise KrakenVadError(
            f"No recordings matching {pattern!r} found {scope} in {input_path}."
        )
    return recordings


def analyze_batch(
    recordings: list[Path],
    options: AnalysisOptions,
    progress: ProgressCallback | None = None,
) -> tuple[list[AnalysisResult], list[tuple[Path, str]]]:
    results: list[AnalysisResult] = []
    errors: list[tuple[Path, str]] = []
    for index, recording in enumerate(recordings, start=1):
        existing = (
            _existing_output_directory(recording, options.output_root)
            if options.skip_existing and not options.overwrite
            else None
        )
        if existing is not None:
            _emit(
                progress,
                "skipped",
                f"Skipping completed recording {index}/{len(recordings)}: "
                f"{recording.name} -> {existing}",
                recording=recording.name,
                current=index,
                total=len(recordings),
            )
            continue
        _emit(
            progress,
            "recording",
            f"Starting recording {index}/{len(recordings)}: {recording.name}",
            recording=recording.name,
            current=index,
            total=len(recordings),
        )
        try:
            result = analyze_recording(recording, options, progress)
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - one failed recording must not abort a batch
            errors.append((recording, f"{type(exc).__name__}: {exc}"))
            _emit(progress, "error", errors[-1][1], recording=recording.name)
    return results, errors


def analyze_recording(
    recording: Path,
    options: AnalysisOptions,
    progress: ProgressCallback | None = None,
) -> AnalysisResult:
    _validate_options(options)

    audio_info = probe_audio(recording)
    filename_recording_start = parse_recording_start(
        recording,
        options.filename_time_format,
        options.timezone,
        options.filename_time_regex,
        options.dst_fold,
    )
    output_directory = _prepare_output_directory(recording, options)
    run_logger = logging.getLogger(
        f"kraken_vad.recording.{os.getpid()}.{time.monotonic_ns()}"
    )
    run_logger.setLevel(logging.INFO)
    run_logger.propagate = False
    log_handler = logging.FileHandler(
        output_directory / "analysis.log", encoding="utf-8"
    )
    log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    run_logger.addHandler(log_handler)
    external_progress = progress

    def logged_progress(event: ProgressEvent) -> None:
        level = logging.ERROR if event.kind == "error" else logging.INFO
        run_logger.log(level, "%s: %s", event.kind, event.message)
        if external_progress:
            external_progress(event)

    progress = logged_progress
    run_logger.info("Starting analysis of %s", recording.resolve())
    save_config(
        output_directory / "effective_config.yaml",
        _effective_config_snapshot(options),
    )
    _emit(
        progress,
        "status",
        "Audio metadata read; building shared PCM cache",
        recording.name,
    )

    temporary_cache: tempfile.TemporaryDirectory[str] | None = None
    if options.no_audio_cache:
        temporary_cache = tempfile.TemporaryDirectory(prefix="kraken-vad-pcm-")
        cache_root = Path(temporary_cache.name)
    else:
        cache_root = options.output_root.resolve() / "_pcm_cache"

    last_decode_percent = -1

    def decode_progress(value: float) -> None:
        nonlocal last_decode_percent
        percent = int(value * 100)
        if percent != last_decode_percent and (percent % 2 == 0 or percent == 100):
            last_decode_percent = percent
            _emit(
                progress,
                "decode_progress",
                f"Decoding/resampling: {percent}%",
                recording.name,
                current=percent,
                total=100,
            )

    try:
        pcm = build_pcm_cache(
            recording,
            cache_root,
            sample_rate=CANONICAL_SAMPLE_RATE,
            progress=decode_progress,
            expected_duration=audio_info.duration_seconds,
        )
        duration_seconds = pcm.duration_seconds
        pcm_caches: dict[int, Any] = {pcm.sample_rate: pcm}
        if pcm.cache_hit:
            _emit(progress, "status", "Reused shared PCM cache", recording.name)

        patterns = load_patterns(options.journal_patterns)
        if options.skip_journal:
            journal_entries = []
            journal_status = "skipped"
        else:
            _emit(progress, "status", "Loading journald events", recording.name)
            journal_entries = load_journal_entries(
                recording_start=filename_recording_start,
                duration_seconds=duration_seconds,
                pre_roll_seconds=options.journal_pre_roll_seconds,
                post_roll_seconds=options.journal_post_roll_seconds,
                patterns=patterns,
                unit=options.unit,
                journal_file=options.journal_file,
                # Pre/post-roll entries remain available for baseline state
                # reconstruction even when the output mode excludes them.
                outside_mode="include",
                naive_timezone=options.timezone,
                timeline_offset_seconds=options.journal_offset_seconds,
                alignment_search_seconds=(
                    options.alignment_search_seconds
                    if options.auto_align_journal
                    else 0.0
                ),
            )
            journal_status = "file" if options.journal_file else "queried"

        detector_results: dict[str, DetectorRunResult] = {}
        for detector_index, detector_name in enumerate(options.detectors, start=1):
            _emit(
                progress,
                "detector",
                f"Running {detector_name} ({detector_index}/{len(options.detectors)})",
                recording.name,
                detector=detector_name,
                current=detector_index,
                total=len(options.detectors),
            )
            executable: str | None = None
            detector_started = time.monotonic()
            try:
                # Environment, cache, import, and model failures belong to this
                # detector. One optional worker must not erase useful results
                # from every other detector in the recording.
                executable = resolve_detector_python(
                    detector_name, options.detector_python
                )
                required_rate = detector_sample_rate(detector_name)
                detector_pcm = pcm_caches.get(required_rate)
                if detector_pcm is None:
                    _emit(
                        progress,
                        "status",
                        f"Building shared {required_rate / 1000:g} kHz PCM cache for {detector_name}",
                        recording.name,
                        detector=detector_name,
                    )
                    detector_pcm = build_pcm_cache(
                        recording,
                        cache_root,
                        sample_rate=required_rate,
                        expected_duration=audio_info.duration_seconds,
                    )
                    pcm_caches[required_rate] = detector_pcm
                detector_result = run_detector_worker(
                    detector_name=detector_name,
                    python_executable=executable,
                    pcm_path=detector_pcm.path,
                    sample_rate=detector_pcm.sample_rate,
                    total_samples=detector_pcm.total_samples,
                    chunk_seconds=options.chunk_seconds,
                    overlap_seconds=options.chunk_overlap_seconds,
                    merge_gap_seconds=options.merge_gap_seconds,
                    detector_config=options.detector_configs[detector_name],
                    recording_name=recording.name,
                    progress=progress,
                )
            except Exception as exc:  # noqa: BLE001 - isolate optional workers
                detector_result = DetectorRunResult(
                    detector=detector_name,
                    status="error",
                    runtime_seconds=time.monotonic() - detector_started,
                    config=options.detector_configs[detector_name],
                    error=f"{type(exc).__name__}: {exc}",
                    python_executable=executable,
                )
            detector_results[detector_name] = detector_result
            if detector_result.status == "error":
                _emit(
                    progress,
                    "error",
                    f"{detector_name} failed: {detector_result.error}",
                    recording.name,
                    detector=detector_name,
                )
            else:
                _emit(
                    progress,
                    "status",
                    f"{detector_name}: {len(detector_result.segments)} segments in "
                    f"{detector_result.runtime_seconds:.1f}s",
                    recording.name,
                    detector=detector_name,
                )

        successful_segments = {
            name: result.segments
            for name, result in detector_results.items()
            if result.status == "ok"
        }

        (
            journal_alignment,
            baseline_segments,
            baseline_metadata,
            recording_start,
        ) = _align_journal_to_audio(
            filename_recording_start=filename_recording_start,
            duration_seconds=duration_seconds,
            pcm=pcm,
            journal_entries=journal_entries,
            successful_segments=successful_segments,
            options=options,
            recording_name=recording.name,
            progress=progress,
        )
        recording_end = recording_start + timedelta(seconds=duration_seconds)
        journal_entries = [
            entry
            for entry in journal_entries
            if -options.journal_pre_roll_seconds
            <= entry.offset_seconds
            <= duration_seconds + options.journal_post_roll_seconds
        ]

        transcription_result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "engine": "openai_whisper",
            "status": "disabled",
            "runtime_seconds": 0.0,
            "model": options.transcription_config.get("model", "turbo"),
            "checked_regions": [],
            "segments": [],
            "evidence_segment_count": 0,
            "text": "",
        }
        if options.transcription_enabled and successful_segments:
            _emit(
                progress,
                "transcription",
                "Preparing bounded detector-activity regions for Whisper",
                recording.name,
                detector="whisper",
            )
            transcription_regions = build_transcription_regions(
                successful_segments,
                duration_seconds,
                options.transcription_config,
            )
            try:
                whisper_configured = (
                    {"whisper": options.transcription_python}
                    if options.transcription_python
                    else {}
                )
                whisper_python = resolve_detector_python("whisper", whisper_configured)
                transcription_result = run_whisper_worker(
                    python_executable=whisper_python,
                    pcm_path=pcm.path,
                    sample_rate=pcm.sample_rate,
                    total_samples=pcm.total_samples,
                    regions=transcription_regions,
                    config=options.transcription_config,
                    recording_name=recording.name,
                    progress=progress,
                )
            except Exception as exc:  # noqa: BLE001 - transcription is optional
                transcription_result = {
                    **transcription_result,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            for item in transcription_result.get("segments", []):
                start = float(item["start_offset_seconds"])
                end = float(item["end_offset_seconds"])
                item["start_wall_clock_time"] = isoformat_millis(
                    recording_start + timedelta(seconds=start)
                )
                item["end_wall_clock_time"] = isoformat_millis(
                    recording_start + timedelta(seconds=end)
                )
                item["source_recording"] = recording.name
            if transcription_result.get("status") == "error":
                _emit(
                    progress,
                    "error",
                    f"whisper failed: {str(transcription_result.get('error', 'unknown error')).splitlines()[0]}",
                    recording.name,
                    detector="whisper",
                )
            else:
                _emit(
                    progress,
                    "status",
                    f"whisper: {transcription_result.get('evidence_segment_count', 0)} "
                    "word-evidence segment(s)",
                    recording.name,
                    detector="whisper",
                )
        elif options.transcription_enabled:
            transcription_result["status"] = "blocked"
            transcription_result["error"] = (
                "Whisper was enabled, but no VAD detector completed successfully."
            )
        write_transcript_outputs(output_directory, transcription_result)
        transcript_checked = transcript_raw_segments(transcription_result)
        transcript_evidence = transcript_raw_segments(
            transcription_result, evidence_only=True
        )

        journal_output_entries = (
            journal_entries
            if options.journal_outside_mode == "include"
            else [
                entry
                for entry in journal_entries
                if entry.recording_relation == "inside_recording"
            ]
        )
        write_jsonl(
            output_directory / "journal.jsonl",
            (entry.to_dict() for entry in journal_output_entries),
        )
        write_json(output_directory / "journal_alignment.json", journal_alignment)
        _write_transmission_files(
            output_directory=output_directory,
            recording_name=recording.name,
            recording_start=recording_start,
            segments=baseline_segments,
            metadata=baseline_metadata,
        )
        for detector_name, detector_result in detector_results.items():
            write_json(
                output_directory / f"{detector_name}.json",
                detector_result.to_dict(recording_start),
            )

        if not successful_segments:
            summary = build_recording_summary(
                recording=recording,
                duration_seconds=duration_seconds,
                recording_start=recording_start,
                detector_results=detector_results,
                transmission_segments=baseline_segments,
                transmission_metadata=baseline_metadata,
                alignment=journal_alignment,
                transcription=transcription_result,
                timeline_summary=None,
                review_count=0,
            )
            _write_summary_files(output_directory, summary)
            _write_metadata(
                output_directory,
                recording,
                audio_info.to_dict(),
                pcm,
                recording_start,
                recording_end,
                filename_recording_start,
                options,
                journal_status,
                journal_entries,
                baseline_metadata,
                journal_alignment,
                detector_results,
                pcm_caches,
                transcription_result,
                timeline_summary=None,
                review_count=0,
                summary=summary,
            )
            raise KrakenVadError(
                "Every requested detector failed. Inspect the detector JSON files and worker "
                "environment setup before retrying."
            )

        _emit(
            progress,
            "status",
            f"Writing {options.timeline_frame_ms} ms comparison timeline",
            recording.name,
        )
        frames = iter_timeline_frames(
            duration_seconds=duration_seconds,
            frame_ms=options.timeline_frame_ms,
            detector_segments=successful_segments,
            requested_detectors=options.detectors,
            baseline_segments=baseline_segments,
            baseline_available=bool(baseline_metadata["comparison_enabled"]),
            recording_start=recording_start,
            transcript_checked_segments=transcript_checked,
            transcript_evidence_segments=transcript_evidence,
        )
        timeline_runs, timeline_summary = write_combined_timeline(
            output_directory / "combined_timeline.jsonl", frames
        )
        pseudo_labels = generate_pseudo_labels(
            timeline_runs, recording_start, options.pause_max_ms
        )
        write_json(output_directory / "pseudo_labels.json", pseudo_labels)

        _emit(progress, "status", "Generating review clips", recording.name)

        def review_progress(current: int, total: int) -> None:
            _emit(
                progress,
                "review_progress",
                f"Review clips: {current}/{total}",
                recording.name,
                current=current,
                total=total,
            )

        review_entries = generate_review_artifacts(
            source=recording,
            review_directory=output_directory / "review",
            duration_seconds=duration_seconds,
            recording_start=recording_start,
            timeline_runs=timeline_runs,
            detector_segments=successful_segments,
            pseudo_labels=pseudo_labels,
            journal_entries=[
                entry
                for entry in journal_entries
                if entry.recording_relation == "inside_recording"
            ],
            transcript_segments=transcription_result.get("segments", []),
            padding_seconds=options.review_padding_seconds,
            max_clip_seconds=options.review_max_clip_seconds,
            max_clips=options.max_review_clips,
            short_burst_ms=options.review_short_burst_ms,
            long_pause_ms=options.review_long_pause_ms,
            confidence_margin=options.review_confidence_margin,
            ambiguous_ending_spread_ms=options.ambiguous_ending_spread_ms,
            progress=review_progress,
        )
        partial = any(result.status != "ok" for result in detector_results.values())
        if options.transcription_enabled and transcription_result.get("status") != "ok":
            partial = True
        summary = build_recording_summary(
            recording=recording,
            duration_seconds=duration_seconds,
            recording_start=recording_start,
            detector_results=detector_results,
            transmission_segments=baseline_segments,
            transmission_metadata=baseline_metadata,
            alignment=journal_alignment,
            transcription=transcription_result,
            timeline_summary=timeline_summary,
            review_count=len(review_entries),
        )
        _write_summary_files(output_directory, summary)
        _write_metadata(
            output_directory,
            recording,
            audio_info.to_dict(),
            pcm,
            recording_start,
            recording_end,
            filename_recording_start,
            options,
            journal_status,
            journal_entries,
            baseline_metadata,
            journal_alignment,
            detector_results,
            pcm_caches,
            transcription_result,
            timeline_summary=timeline_summary,
            review_count=len(review_entries),
            summary=summary,
        )
        _emit(
            progress,
            "complete",
            f"Finished {recording.name}: {output_directory}",
            recording.name,
        )
        return AnalysisResult(
            recording=recording,
            output_directory=output_directory,
            detector_results=detector_results,
            review_clip_count=len(review_entries),
            partial=partial,
            summary=summary,
        )
    finally:
        if temporary_cache is not None:
            temporary_cache.cleanup()
        run_logger.info("Analysis process finished")
        log_handler.flush()
        log_handler.close()
        run_logger.removeHandler(log_handler)


def _align_journal_to_audio(
    filename_recording_start: Any,
    duration_seconds: float,
    pcm: Any,
    journal_entries: list[Any],
    successful_segments: dict[str, list[SpeechSegment]],
    options: AnalysisOptions,
    recording_name: str,
    progress: ProgressCallback | None,
) -> tuple[dict[str, Any], list[RawSegment], dict[str, Any], Any]:
    manual_offset = (
        0.0 if options.skip_journal else float(options.journal_offset_seconds)
    )
    total_offset = manual_offset
    auto_applied = False
    energy_metadata: dict[str, object] = {
        "available": False,
        "reason": "Automatic alignment was not requested.",
    }
    initial_segments, _ = build_transmission_baseline(journal_entries, duration_seconds)

    if options.skip_journal:
        estimate_payload: dict[str, Any] = {
            "available": False,
            "confidence": "LOW",
            "reason": "Journal integration was skipped.",
        }
    elif options.auto_align_journal and initial_segments:
        _emit(
            progress,
            "alignment",
            "Estimating journal/audio clock alignment",
            recording_name,
        )
        energy_segments, energy_metadata = detect_energy_activity(
            pcm.path,
            pcm.sample_rate,
            pcm.total_samples,
            frame_seconds=options.alignment_step_ms / 1000.0,
        )
        activity_references: dict[str, list[RawSegment]] = {
            name: list(segments) for name, segments in successful_segments.items()
        }
        if energy_segments:
            activity_references["pcm_energy"] = energy_segments
        estimate = estimate_journal_alignment(
            duration_seconds=duration_seconds,
            transmission_segments=initial_segments,
            activity_references=activity_references,
            search_seconds=options.alignment_search_seconds,
            step_seconds=options.alignment_step_ms / 1000.0,
        )
        estimate_payload = estimate.to_dict()
        if estimate.available and confidence_at_least(
            estimate.confidence, options.alignment_min_confidence
        ):
            total_offset += estimate.suggested_shift_seconds
            auto_applied = True
            apply_journal_timeline_offset(
                journal_entries, total_offset, duration_seconds
            )
            _emit(
                progress,
                "alignment",
                f"Applied journal shift {total_offset:+.3f}s "
                f"({estimate.confidence.lower()} confidence)",
                recording_name,
            )
        else:
            _emit(
                progress,
                "alignment",
                "Automatic journal shift not applied; confidence was insufficient",
                recording_name,
            )
    else:
        estimate_payload = {
            "available": False,
            "confidence": "LOW",
            "reason": (
                "Automatic alignment was disabled."
                if not options.auto_align_journal
                else "No Kraken transmission intervals were reconstructed."
            ),
        }

    # Reapply the manual value as the canonical total even when auto alignment
    # was unavailable. This also normalizes relation flags after expanded reads.
    if not auto_applied:
        apply_journal_timeline_offset(journal_entries, total_offset, duration_seconds)

    final_segments, baseline_metadata = build_transmission_baseline(
        journal_entries, duration_seconds
    )
    filename_has_seconds = "%S" in options.filename_time_format
    clock_is_trusted = (
        not options.auto_align_journal
        or auto_applied
        or filename_has_seconds
        or abs(manual_offset) > 1e-9
    )
    comparison_enabled = bool(baseline_metadata["available"] and clock_is_trusted)
    baseline_metadata.update(
        {
            "comparison_enabled": comparison_enabled,
            "clock_alignment_trusted": clock_is_trusted,
            "comparison_note": (
                "Kraken transmission state participates in timeline disagreement scoring."
                if comparison_enabled
                else (
                    "Intervals were preserved but excluded from disagreement scoring because "
                    "the filename has minute-only precision and automatic alignment was inconclusive."
                    if baseline_metadata["available"]
                    else "No usable transmission intervals were reconstructed."
                )
            ),
        }
    )
    aligned_recording_start = filename_recording_start - timedelta(seconds=total_offset)
    alignment = {
        "schema_version": SCHEMA_VERSION,
        "status": "skipped" if options.skip_journal else "available",
        "offset_convention": (
            "Seconds added to raw journal offsets. Positive moves journal events later "
            "on the audio timeline; negative moves them earlier."
        ),
        "filename_recording_start_time": isoformat_millis(filename_recording_start),
        "aligned_recording_start_time": isoformat_millis(aligned_recording_start),
        "filename_includes_seconds": filename_has_seconds,
        "manual_offset_seconds": round(manual_offset, 3),
        "auto_requested": bool(options.auto_align_journal and not options.skip_journal),
        "auto_applied": auto_applied,
        "suggested_auto_shift_seconds": estimate_payload.get(
            "suggested_shift_seconds", 0.0
        ),
        "total_offset_seconds": round(total_offset, 3),
        "confidence": estimate_payload.get("confidence", "LOW"),
        "minimum_confidence": options.alignment_min_confidence,
        "search_seconds": options.alignment_search_seconds,
        "step_ms": options.alignment_step_ms,
        "estimate": estimate_payload,
        "energy_reference": energy_metadata,
        "comparison_enabled": comparison_enabled,
    }
    return alignment, final_segments, baseline_metadata, aligned_recording_start


def _write_transmission_files(
    output_directory: Path,
    recording_name: str,
    recording_start: Any,
    segments: list[RawSegment],
    metadata: dict[str, Any],
) -> None:
    normalized = [
        SpeechSegment(
            start=segment.start,
            end=segment.end,
            confidence=None,
            metadata=segment.metadata,
            detector="kraken_transmission",
            source_recording=recording_name,
        )
        for segment in segments
    ]
    segment_payloads = [item.to_dict(recording_start) for item in normalized]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "detector": "kraken_transmission",
        **metadata,
        "segments": segment_payloads,
    }
    write_json(output_directory / "kraken_transmission.json", payload)
    legacy_segments = []
    for item in segment_payloads:
        copied = dict(item)
        copied["detector"] = "kraken_threshold"
        legacy_segments.append(copied)
    write_json(
        output_directory / "kraken_threshold.json",
        {
            **payload,
            "detector": "kraken_threshold",
            "deprecated_alias_for": "kraken_transmission.json",
            "segments": legacy_segments,
        },
    )


def _write_summary_files(output_directory: Path, summary: dict[str, Any]) -> None:
    write_json(output_directory / "summary.json", summary)
    temporary = output_directory / "summary.txt.tmp"
    temporary.write_text(render_summary_text(summary), encoding="utf-8")
    os.replace(temporary, output_directory / "summary.txt")


def resolve_detector_python(detector: str, configured: dict[str, str]) -> str:
    # Environment variables remain useful for cron/container overrides and
    # retain compatibility with V2. YAML is the durable fallback.
    value = os.getenv(f"KRAKEN_VAD_{detector.upper()}_PYTHON") or configured.get(
        detector
    )
    if not value:
        return sys.executable
    candidate = Path(value).expanduser()
    if candidate.is_file():
        # Do not resolve this symlink: venv/bin/python commonly points at the base
        # interpreter, and resolving it would silently discard the virtualenv.
        return str(candidate.absolute())
    resolved = shutil.which(value)
    if resolved:
        return resolved
    raise KrakenVadError(
        f"Python executable for {detector} was not found: {value!r}. Check "
        f"--detector-python {detector}=... or KRAKEN_VAD_{detector.upper()}_PYTHON."
    )


def run_detector_worker(
    detector_name: str,
    python_executable: str,
    pcm_path: Path,
    sample_rate: int,
    total_samples: int,
    chunk_seconds: float,
    overlap_seconds: float,
    merge_gap_seconds: float,
    detector_config: dict[str, Any],
    recording_name: str,
    progress: ProgressCallback | None,
) -> DetectorRunResult:
    command = [
        python_executable,
        "-m",
        "kraken_vad.worker",
        "--detector",
        detector_name,
        "--pcm",
        str(pcm_path),
        "--sample-rate",
        str(sample_rate),
        "--total-samples",
        str(total_samples),
        "--chunk-seconds",
        str(chunk_seconds),
        "--chunk-overlap-seconds",
        str(overlap_seconds),
        "--merge-gap-seconds",
        str(merge_gap_seconds),
        "--config-json",
        json.dumps(detector_config, separators=(",", ":")),
    ]
    started = time.monotonic()
    result_payload: dict[str, Any] | None = None
    error_payload: str | None = None
    project_root = Path(__file__).resolve().parent.parent
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    if detector_name == "pyannote" and bool(
        detector_config.get("allow_legacy_checkpoint_loading", True)
    ):
        # PyTorch 2.6 changed torch.load's default. The official legacy
        # pyannote checkpoint contains trusted configuration objects and needs
        # the former behavior. This is scoped to the isolated pyannote worker.
        environment.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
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
            return DetectorRunResult(
                detector=detector_name,
                status="error",
                runtime_seconds=time.monotonic() - started,
                config=detector_config,
                error=f"Could not start worker: {exc}",
                python_executable=python_executable,
            )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                cleaned = line.strip()
                if not cleaned:
                    continue
                try:
                    event = json.loads(cleaned)
                except json.JSONDecodeError:
                    _emit(
                        progress,
                        "worker_log",
                        cleaned[-500:],
                        recording_name,
                        detector=detector_name,
                    )
                    continue
                event_type = event.get("type")
                if event_type == "progress":
                    _emit(
                        progress,
                        "detector_progress",
                        f"{detector_name}: chunk {event['chunk_index']}/{event['chunk_count']} "
                        f"({event['audio_seconds_complete']:.1f}/{event['audio_seconds_total']:.1f}s)",
                        recording_name,
                        detector=detector_name,
                        current=int(event["chunk_index"]),
                        total=int(event["chunk_count"]),
                    )
                elif event_type == "status":
                    _emit(
                        progress,
                        "status",
                        f"{detector_name}: {event.get('message', '')}",
                        recording_name,
                        detector=detector_name,
                    )
                elif event_type == "heartbeat":
                    elapsed = float(event.get("elapsed_seconds", 0.0))
                    _emit(
                        progress,
                        "heartbeat",
                        f"{detector_name}: still working ({elapsed:.0f}s elapsed)",
                        recording_name,
                        detector=detector_name,
                        current=round(elapsed),
                    )
                elif event_type == "ready":
                    _emit(
                        progress,
                        "status",
                        f"{detector_name}: model ready",
                        recording_name,
                        detector=detector_name,
                    )
                elif event_type == "result":
                    result_payload = event
                elif event_type == "error":
                    error_payload = str(event.get("error", "worker error"))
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

    runtime = time.monotonic() - started
    if return_code != 0 or result_payload is None:
        detail = error_payload or f"Worker exited with status {return_code}"
        if stderr_text.strip():
            detail += "\n" + stderr_text.strip()[-4000:]
        return DetectorRunResult(
            detector=detector_name,
            status="error",
            runtime_seconds=runtime,
            config=detector_config,
            error=detail,
            python_executable=python_executable,
        )

    segments: list[SpeechSegment] = []
    for raw in result_payload.get("segments", []):
        segments.append(
            SpeechSegment(
                start=float(raw["start_offset_seconds"]),
                end=float(raw["end_offset_seconds"]),
                confidence=(
                    None if raw.get("confidence") is None else float(raw["confidence"])
                ),
                metadata=dict(raw.get("metadata") or {}),
                detector=detector_name,
                source_recording=recording_name,
            )
        )
    return DetectorRunResult(
        detector=detector_name,
        status="ok",
        runtime_seconds=runtime,
        segments=segments,
        config={
            **detector_config,
            "worker_inference_runtime_seconds": round(
                float(result_payload.get("runtime_seconds", runtime)), 3
            ),
        },
        python_executable=python_executable,
    )


def _prepare_output_directory(recording: Path, options: AnalysisOptions) -> Path:
    root = options.output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / safe_output_name(recording)
    if target.exists() and options.overwrite:
        if root not in target.resolve().parents:
            raise KrakenVadError(
                f"Refusing to overwrite output outside {root}: {target}"
            )
        shutil.rmtree(target)
    elif target.exists():
        suffix = 2
        while (root / f"{target.name}-{suffix}").exists():
            suffix += 1
        target = root / f"{target.name}-{suffix}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def _existing_output_directory(recording: Path, output_root: Path) -> Path | None:
    """Return a completed exact-name output for cron-friendly incremental runs."""
    target = output_root.expanduser().resolve() / safe_output_name(recording)
    metadata_path = target / "metadata.json"
    summary_path = target / "summary.json"
    if not metadata_path.is_file() or not summary_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    source_path = metadata.get("source_path")
    if source_path and Path(str(source_path)).resolve() != recording.resolve():
        return None
    source_stat = metadata.get("source_stat") or {}
    stat = recording.stat()
    if source_stat:
        if int(source_stat.get("size", -1)) != stat.st_size:
            return None
        if int(source_stat.get("mtime_ns", -1)) != stat.st_mtime_ns:
            return None
    return target


def _validate_options(options: AnalysisOptions) -> None:
    if not options.detectors:
        raise KrakenVadError("At least one detector is required.")
    if len(set(options.detectors)) != len(options.detectors):
        raise KrakenVadError("Detector list contains duplicates.")
    unknown = [name for name in options.detectors if name not in DETECTOR_NAMES]
    if unknown:
        raise KrakenVadError(f"Unknown detector(s): {', '.join(unknown)}")
    if any(name not in options.detector_configs for name in options.detectors):
        raise KrakenVadError("A requested detector has no configuration object.")
    if options.chunk_seconds <= 0:
        raise KrakenVadError("--chunk-seconds must be positive.")
    if options.chunk_overlap_seconds < 0:
        raise KrakenVadError("--chunk-overlap-seconds cannot be negative.")
    if options.chunk_overlap_seconds >= options.chunk_seconds:
        raise KrakenVadError("Chunk overlap must be smaller than chunk length.")
    if options.merge_gap_seconds < 0:
        raise KrakenVadError("--merge-gap-seconds cannot be negative.")
    if options.timeline_frame_ms <= 0:
        raise KrakenVadError("--timeline-frame-ms must be positive.")
    if options.pause_max_ms < 0:
        raise KrakenVadError("--pause-max-ms cannot be negative.")
    if options.journal_pre_roll_seconds < 0 or options.journal_post_roll_seconds < 0:
        raise KrakenVadError("Journal pre-roll and post-roll cannot be negative.")
    if options.alignment_search_seconds < 0:
        raise KrakenVadError("--alignment-search-seconds cannot be negative.")
    if options.alignment_step_ms <= 0:
        raise KrakenVadError("--alignment-step-ms must be positive.")
    if options.alignment_min_confidence.upper() not in {"LOW", "MEDIUM", "HIGH"}:
        raise KrakenVadError("--alignment-min-confidence must be LOW, MEDIUM, or HIGH.")
    if options.journal_outside_mode not in {"include", "exclude"}:
        raise KrakenVadError("Journal outside mode must be 'include' or 'exclude'.")
    if options.skip_journal and options.journal_file is not None:
        raise KrakenVadError("Choose either skip-journal or a journal file, not both.")
    if options.review_padding_seconds < 0:
        raise KrakenVadError("--review-padding-seconds cannot be negative.")
    if options.review_max_clip_seconds <= 0:
        raise KrakenVadError("--review-max-clip-seconds must be positive.")
    if options.max_review_clips < 0:
        raise KrakenVadError("--max-review-clips cannot be negative.")
    if options.review_short_burst_ms < 0 or options.review_long_pause_ms < 0:
        raise KrakenVadError("Review duration thresholds cannot be negative.")
    if options.review_confidence_margin < 0:
        raise KrakenVadError("--review-confidence-margin cannot be negative.")
    if options.ambiguous_ending_spread_ms < 0:
        raise KrakenVadError("--ambiguous-ending-spread-ms cannot be negative.")
    if options.transcription_enabled:
        maximum_region = float(
            options.transcription_config.get("max_region_seconds", 28.0)
        )
        if maximum_region <= 0 or maximum_region > 30:
            raise KrakenVadError(
                "Whisper max_region_seconds must be greater than zero and no more than 30."
            )


def _write_metadata(
    output_directory: Path,
    recording: Path,
    audio_info: dict[str, Any],
    pcm: Any,
    recording_start: Any,
    recording_end: Any,
    filename_recording_start: Any,
    options: AnalysisOptions,
    journal_status: str,
    journal_entries: list[Any],
    baseline_metadata: dict[str, Any],
    journal_alignment: dict[str, Any],
    detector_results: dict[str, DetectorRunResult],
    pcm_caches: dict[int, Any],
    transcription_result: dict[str, Any],
    timeline_summary: dict[str, Any] | None,
    review_count: int,
    summary: dict[str, Any],
) -> None:
    write_json(
        output_directory / "metadata.json",
        {
            "schema_version": SCHEMA_VERSION,
            "runner": "kraken-relay-vad",
            "source_recording": recording.name,
            "source_path": str(recording.resolve()),
            "source_stat": {
                "size": recording.stat().st_size,
                "mtime_ns": recording.stat().st_mtime_ns,
            },
            "filename_recording_start_time": isoformat_millis(filename_recording_start),
            "recording_start_time": isoformat_millis(recording_start),
            "recording_end_time": isoformat_millis(recording_end),
            "timezone": options.timezone,
            "filename_time_format": options.filename_time_format,
            "filename_time_regex": options.filename_time_regex,
            "audio": audio_info,
            "canonical_audio": {
                "sample_rate": pcm.sample_rate,
                "total_samples": pcm.total_samples,
                "duration_seconds": pcm.duration_seconds,
                "sample_format": "signed 16-bit little-endian mono",
                "cache_hit": pcm.cache_hit,
            },
            "pcm_caches": {
                str(rate): {
                    "sample_rate": cache.sample_rate,
                    "total_samples": cache.total_samples,
                    "duration_seconds": cache.duration_seconds,
                    "cache_hit": cache.cache_hit,
                }
                for rate, cache in pcm_caches.items()
            },
            "configuration": {
                "unit": options.unit,
                "detectors": options.detectors,
                "detector_python": options.detector_python,
                "chunk_seconds": options.chunk_seconds,
                "chunk_overlap_seconds": options.chunk_overlap_seconds,
                "timeline_frame_ms": options.timeline_frame_ms,
                "pause_max_ms": options.pause_max_ms,
                "review_padding_seconds": options.review_padding_seconds,
                "journal_pre_roll_seconds": options.journal_pre_roll_seconds,
                "journal_post_roll_seconds": options.journal_post_roll_seconds,
                "journal_outside_mode": options.journal_outside_mode,
                "journal_offset_seconds": options.journal_offset_seconds,
                "auto_align_journal": options.auto_align_journal,
                "alignment_search_seconds": options.alignment_search_seconds,
                "alignment_step_ms": options.alignment_step_ms,
                "alignment_min_confidence": options.alignment_min_confidence,
                "skip_existing": options.skip_existing,
                "transcription_enabled": options.transcription_enabled,
                "transcription_python": options.transcription_python,
                "transcription": options.transcription_config,
                "config_path": str(options.config_path)
                if options.config_path
                else None,
            },
            "journal": {
                "status": journal_status,
                "queried_entry_count": len(journal_entries),
                "written_entry_count": (
                    len(journal_entries)
                    if options.journal_outside_mode == "include"
                    else sum(
                        entry.recording_relation == "inside_recording"
                        for entry in journal_entries
                    )
                ),
                "unit": options.unit,
                "source_file": str(options.journal_file)
                if options.journal_file
                else None,
                "alignment": journal_alignment,
            },
            "kraken_transmission_baseline": baseline_metadata,
            "kraken_threshold_baseline": {
                **baseline_metadata,
                "deprecated_alias_for": "kraken_transmission_baseline",
            },
            "detectors": {
                name: {
                    "status": result.status,
                    "runtime_seconds": round(result.runtime_seconds, 3),
                    "segment_count": len(result.segments),
                    "error": result.error,
                }
                for name, result in detector_results.items()
            },
            "transcription": transcription_result,
            "timeline": timeline_summary,
            "review_clip_count": review_count,
            "summary": summary,
            "partial": bool(
                any(result.status != "ok" for result in detector_results.values())
                or (
                    options.transcription_enabled
                    and transcription_result.get("status") != "ok"
                )
            ),
            "pseudo_label_warning": "Generated labels are not ground truth.",
        },
    )


def _effective_config_snapshot(options: AnalysisOptions) -> dict[str, Any]:
    """Capture persisted YAML plus any one-run CLI overrides."""
    snapshot = deepcopy(options.effective_config or DEFAULT_CONFIG)
    snapshot["recordings"].update(
        {
            "timezone": options.timezone,
            "filename_time_format": options.filename_time_format,
            "filename_time_regex": options.filename_time_regex,
            "dst_fold": options.dst_fold,
        }
    )
    snapshot["output"].update(
        {
            "directory": str(options.output_root),
            "overwrite": options.overwrite,
            "skip_existing": options.skip_existing,
            "audio_cache": not options.no_audio_cache,
        }
    )
    snapshot["journal"].update(
        {
            "skip": options.skip_journal,
            "file": str(options.journal_file) if options.journal_file else None,
            "unit": options.unit,
            "patterns": str(options.journal_patterns)
            if options.journal_patterns
            else None,
            "pre_roll_seconds": options.journal_pre_roll_seconds,
            "post_roll_seconds": options.journal_post_roll_seconds,
            "outside_mode": options.journal_outside_mode,
            "manual_offset_seconds": options.journal_offset_seconds,
            "auto_align": options.auto_align_journal,
            "alignment_search_seconds": options.alignment_search_seconds,
            "alignment_step_ms": options.alignment_step_ms,
            "alignment_min_confidence": options.alignment_min_confidence,
        }
    )
    snapshot["detectors"].update(
        {
            "enabled": list(options.detectors),
            "python": dict(options.detector_python),
            "settings": deepcopy(options.detector_configs),
        }
    )
    snapshot["transcription"].update(deepcopy(options.transcription_config))
    snapshot["transcription"].update(
        {
            "enabled": options.transcription_enabled,
            "python": options.transcription_python,
        }
    )
    snapshot["analysis"].update(
        {
            "chunk_seconds": options.chunk_seconds,
            "chunk_overlap_seconds": options.chunk_overlap_seconds,
            "merge_gap_seconds": options.merge_gap_seconds,
            "timeline_frame_ms": options.timeline_frame_ms,
            "pause_max_ms": options.pause_max_ms,
        }
    )
    snapshot["review"].update(
        {
            "padding_seconds": options.review_padding_seconds,
            "max_clip_seconds": options.review_max_clip_seconds,
            "max_clips": options.max_review_clips,
            "short_burst_ms": options.review_short_burst_ms,
            "long_pause_ms": options.review_long_pause_ms,
            "confidence_margin": options.review_confidence_margin,
            "ambiguous_ending_spread_ms": options.ambiguous_ending_spread_ms,
        }
    )
    snapshot.setdefault("run", {})["allow_partial"] = options.allow_partial
    return snapshot


def _emit(
    callback: ProgressCallback | None,
    kind: str,
    message: str,
    recording: str | None = None,
    detector: str | None = None,
    current: int | None = None,
    total: int | None = None,
) -> None:
    if callback:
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
