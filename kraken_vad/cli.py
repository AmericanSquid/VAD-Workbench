from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import strftime
from typing import Any

from . import __version__
from .config import load_config, resolve_configured_path
from .detectors import DETECTOR_NAMES
from .models import ProgressEvent
from .runner import (
    AnalysisOptions,
    analysis_options_from_config,
    analyze_batch,
    discover_recordings,
    load_detector_configs,
)
from .util import KrakenVadError, parse_name_value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kraken-vad",
        description="Compare VAD systems, Kraken logs, and optional Whisper evidence.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze", help="Analyze MP3 files using shared YAML defaults"
    )
    analyze.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Optional override for recordings.input in the YAML config",
    )
    analyze.add_argument("--config", type=Path, help="YAML configuration file")
    _add_analysis_arguments(analyze)
    analyze.add_argument("--glob", default=None, help="Directory input pattern")
    analyze.add_argument(
        "--recursive", action=argparse.BooleanOptionalAction, default=None
    )
    analyze.add_argument("--limit", type=int, default=None)
    analyze.add_argument("--quiet", action="store_true")

    tui = subparsers.add_parser("tui", help="Open the curses interface")
    tui.add_argument("input", nargs="?", type=Path)
    tui.add_argument("--config", type=Path, help="YAML configuration file")

    doctor = subparsers.add_parser(
        "doctor", help="Check worker dependencies, Pyannote auth, and model loading"
    )
    doctor.add_argument("--config", type=Path, help="YAML configuration file")
    doctor.add_argument(
        "--detectors",
        help="Comma-separated detectors/components, 'enabled', or 'all'",
    )
    doctor.add_argument(
        "--load-models",
        action="store_true",
        help="Actually download/load models after dependency checks",
    )
    return parser


def _add_analysis_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--unit", default=None)
    parser.add_argument("--timezone", default=None)
    parser.add_argument("--filename-time-format", default=None)
    parser.add_argument("--filename-time-regex", default=None)
    parser.add_argument("--dst-fold", type=int, choices=(0, 1), default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--detectors",
        default=None,
        help=f"Comma-separated VAD list; available: {','.join(DETECTOR_NAMES)}",
    )
    parser.add_argument(
        "--detector-python",
        action="append",
        metavar="NAME=PATH",
        help="Override one isolated worker Python executable",
    )
    parser.add_argument(
        "--detector-config", type=Path, help="Optional legacy JSON detector overrides"
    )
    parser.add_argument("--chunk-seconds", type=float, default=None)
    parser.add_argument("--chunk-overlap-seconds", type=float, default=None)
    parser.add_argument("--merge-gap-seconds", type=float, default=None)
    parser.add_argument("--timeline-frame-ms", type=int, default=None)
    parser.add_argument("--pause-max-ms", type=int, default=None)

    journal = parser.add_mutually_exclusive_group()
    journal.add_argument("--skip-journal", action="store_true", default=None)
    journal.add_argument("--journal-file", type=Path, default=None)
    parser.add_argument("--journal-patterns", type=Path, default=None)
    parser.add_argument("--journal-pre-roll-seconds", type=float, default=None)
    parser.add_argument("--journal-post-roll-seconds", type=float, default=None)
    parser.add_argument(
        "--journal-outside-mode", choices=("include", "exclude"), default=None
    )
    parser.add_argument("--journal-offset-seconds", type=float, default=None)
    parser.add_argument(
        "--auto-align-journal",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--alignment-search-seconds", type=float, default=None)
    parser.add_argument("--alignment-step-ms", type=int, default=None)
    parser.add_argument(
        "--alignment-min-confidence",
        choices=("LOW", "MEDIUM", "HIGH"),
        default=None,
    )

    parser.add_argument("--review-padding-seconds", type=float, default=None)
    parser.add_argument("--review-max-clip-seconds", type=float, default=None)
    parser.add_argument("--max-review-clips", type=int, default=None)
    parser.add_argument("--review-short-burst-ms", type=int, default=None)
    parser.add_argument("--review-long-pause-ms", type=int, default=None)
    parser.add_argument("--review-confidence-margin", type=float, default=None)
    parser.add_argument("--ambiguous-ending-spread-ms", type=int, default=None)
    parser.add_argument("--no-audio-cache", action="store_true", default=None)
    parser.add_argument(
        "--overwrite", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--allow-partial", action=argparse.BooleanOptionalAction, default=None
    )

    parser.add_argument(
        "--transcribe", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--whisper-python", type=Path, default=None)
    parser.add_argument("--whisper-model", default=None)
    parser.add_argument("--whisper-language", default=None)
    parser.add_argument("--whisper-device", default=None)


def options_from_args(
    args: argparse.Namespace,
    config: dict[str, Any] | None = None,
    config_path: Path | None = None,
) -> AnalysisOptions:
    if config is None or config_path is None:
        config, config_path = load_config(args.config)
    options = analysis_options_from_config(config, config_path)

    if args.detectors is not None:
        options.detectors = _parse_detector_list(args.detectors)
    options.detector_python.update(
        parse_name_value(args.detector_python, "--detector-python")
    )
    options.detector_configs = load_detector_configs(
        args.detector_config, options.detector_configs
    )

    direct = {
        "timezone": "timezone",
        "filename_time_format": "filename_time_format",
        "filename_time_regex": "filename_time_regex",
        "dst_fold": "dst_fold",
        "unit": "unit",
        "chunk_seconds": "chunk_seconds",
        "chunk_overlap_seconds": "chunk_overlap_seconds",
        "merge_gap_seconds": "merge_gap_seconds",
        "timeline_frame_ms": "timeline_frame_ms",
        "pause_max_ms": "pause_max_ms",
        "journal_pre_roll_seconds": "journal_pre_roll_seconds",
        "journal_post_roll_seconds": "journal_post_roll_seconds",
        "journal_outside_mode": "journal_outside_mode",
        "journal_offset_seconds": "journal_offset_seconds",
        "auto_align_journal": "auto_align_journal",
        "alignment_search_seconds": "alignment_search_seconds",
        "alignment_step_ms": "alignment_step_ms",
        "alignment_min_confidence": "alignment_min_confidence",
        "review_padding_seconds": "review_padding_seconds",
        "review_max_clip_seconds": "review_max_clip_seconds",
        "max_review_clips": "max_review_clips",
        "review_short_burst_ms": "review_short_burst_ms",
        "review_long_pause_ms": "review_long_pause_ms",
        "review_confidence_margin": "review_confidence_margin",
        "ambiguous_ending_spread_ms": "ambiguous_ending_spread_ms",
        "overwrite": "overwrite",
        "skip_existing": "skip_existing",
        "allow_partial": "allow_partial",
    }
    for argument, attribute in direct.items():
        value = getattr(args, argument)
        if value is not None:
            setattr(options, attribute, value)

    if args.output is not None:
        options.output_root = args.output.expanduser().resolve()
    if args.journal_file is not None:
        options.journal_file = args.journal_file.expanduser().resolve()
        options.skip_journal = False
    elif args.skip_journal:
        options.skip_journal = True
        options.journal_file = None
    if args.journal_patterns is not None:
        options.journal_patterns = args.journal_patterns.expanduser().resolve()
    if args.no_audio_cache:
        options.no_audio_cache = True

    if args.transcribe is not None:
        options.transcription_enabled = args.transcribe
    if args.whisper_python is not None:
        options.transcription_python = str(args.whisper_python.expanduser().resolve())
    for argument, key in (
        ("whisper_model", "model"),
        ("whisper_language", "language"),
        ("whisper_device", "device"),
    ):
        value = getattr(args, argument)
        if value is not None:
            options.transcription_config[key] = value
    return options


def console_progress(event: ProgressEvent) -> None:
    if event.kind == "heartbeat":
        elapsed = event.current or 0
        if elapsed < 20 or elapsed % 20 > 1:
            return
    stamp = strftime("%H:%M:%S")
    print(f"[{stamp}] {event.message}", file=sys.stderr, flush=True)


def run_analyze(args: argparse.Namespace) -> int:
    config, config_path = load_config(args.config)
    options = options_from_args(args, config, config_path)
    inputs = list(args.inputs)
    if not inputs:
        configured_inputs = config["recordings"].get("input", ".")
        values = (
            configured_inputs
            if isinstance(configured_inputs, list)
            else [configured_inputs]
        )
        inputs = []
        for value in values:
            resolved = resolve_configured_path(value, config_path)
            if resolved is not None:
                inputs.append(resolved)
    if not inputs:
        raise KrakenVadError(
            "No recordings were supplied and recordings.input is empty in the config."
        )

    pattern = args.glob or str(config["recordings"].get("glob", "*.mp3"))
    recursive = (
        bool(args.recursive)
        if args.recursive is not None
        else bool(config["recordings"].get("recursive", False))
    )
    limit = args.limit
    if limit is None:
        configured_limit = config["recordings"].get("limit")
        limit = int(configured_limit) if configured_limit is not None else None

    recordings: list[Path] = []
    seen: set[Path] = set()
    for input_path in inputs:
        for recording in discover_recordings(input_path, pattern, recursive):
            if recording not in seen:
                seen.add(recording)
                recordings.append(recording)
    recordings.sort()
    if limit is not None:
        if limit <= 0:
            raise KrakenVadError("--limit must be positive.")
        recordings = recordings[:limit]
    progress = None if args.quiet else console_progress
    results, errors = analyze_batch(recordings, options, progress)

    for result in results:
        condition = "partial" if result.partial else "complete"
        print(
            f"{result.recording.name}: {condition}; {result.review_clip_count} review clips -> "
            f"{result.output_directory}"
        )
    for recording, error in errors:
        print(f"ERROR {recording}: {error}", file=sys.stderr)
    if not results and not errors:
        print("No new recordings needed analysis; completed outputs were skipped.")

    partial_failure = (
        any(result.partial for result in results) and not options.allow_partial
    )
    return 1 if errors or partial_failure else 0


def run_doctor(args: argparse.Namespace) -> int:
    from .diagnostics import check_components, valid_component_names

    config, config_path = load_config(args.config)
    options = analysis_options_from_config(config, config_path)
    requested = (args.detectors or "enabled").strip().lower()
    if requested == "all":
        names = list(valid_component_names())
    elif requested == "enabled":
        names = list(options.detectors)
        if options.transcription_enabled:
            names.append("whisper")
    else:
        names = [item.strip() for item in requested.split(",") if item.strip()]
    invalid = [name for name in names if name not in valid_component_names()]
    if invalid:
        raise KrakenVadError(
            f"Unknown doctor component(s): {', '.join(invalid)}. Choose from "
            f"{', '.join(valid_component_names())}."
        )
    print(f"Config: {config_path}")
    results = check_components(options, names, load_models=args.load_models)
    for result in results:
        print(f"{result['component']:<10} {result['status']:<5} {result['message']}")
    return 1 if any(item["status"] != "OK" for item in results) else 0


def _parse_detector_list(value: str) -> list[str]:
    detectors = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not detectors:
        raise KrakenVadError("--detectors cannot be empty.")
    unknown = [name for name in detectors if name not in DETECTOR_NAMES]
    if unknown:
        raise KrakenVadError(
            f"Unknown detector(s): {', '.join(unknown)}. Choose from "
            f"{', '.join(DETECTOR_NAMES)}."
        )
    if len(set(detectors)) != len(detectors):
        raise KrakenVadError("--detectors contains duplicates.")
    return detectors


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            return run_analyze(args)
        if args.command == "tui":
            from .tui import launch_tui

            return launch_tui(args.input, args.config)
        if args.command == "doctor":
            return run_doctor(args)
        parser.error("unknown command")
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except KrakenVadError as exc:
        print(f"kraken-vad: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
