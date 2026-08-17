from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .models import SCHEMA_VERSION, DetectorRunResult, RawSegment, isoformat_millis


def build_recording_summary(
    recording: Path,
    duration_seconds: float,
    recording_start: datetime,
    detector_results: dict[str, DetectorRunResult],
    transmission_segments: list[RawSegment],
    transmission_metadata: dict[str, Any],
    alignment: dict[str, Any],
    transcription: dict[str, Any],
    timeline_summary: dict[str, Any] | None,
    review_count: int,
) -> dict[str, Any]:
    detectors: dict[str, Any] = {}
    for name, result in detector_results.items():
        speech_seconds = sum(segment.duration for segment in result.segments)
        detectors[name] = {
            "status": result.status,
            "segment_count": len(result.segments),
            "speech_seconds": round(speech_seconds, 3),
            "speech_percent": round(100.0 * speech_seconds / duration_seconds, 3)
            if duration_seconds
            else 0.0,
            "runtime_seconds": round(result.runtime_seconds, 3),
            "error_summary": result.error.splitlines()[0] if result.error else None,
        }

    transmission_seconds = sum(segment.duration for segment in transmission_segments)
    warnings: list[str] = []
    failed = [name for name, value in detectors.items() if value["status"] != "ok"]
    if failed:
        warnings.append("Detector failure(s): " + ", ".join(failed) + ".")
    if alignment.get("auto_requested") and not alignment.get("auto_applied"):
        warnings.append(
            "Automatic journal alignment was not applied; inspect its confidence and suggestion."
        )
    if transmission_metadata.get("available") and not transmission_metadata.get(
        "comparison_enabled", True
    ):
        warnings.append(
            "Kraken transmission intervals were reconstructed but excluded from disagreement scoring because clock alignment was uncertain."
        )
    if not transmission_metadata.get("available"):
        warnings.append("No usable Kraken transmission baseline was reconstructed.")
    if transcription.get("status") in {"error", "blocked"}:
        warnings.append(
            "Whisper transcription did not complete: "
            + str(transcription.get("error", "unknown error")).splitlines()[0]
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "source_recording": recording.name,
        "duration_seconds": round(duration_seconds, 3),
        "recording_start_time": isoformat_millis(recording_start),
        "journal_alignment": alignment,
        "kraken_transmissions": {
            "available": bool(transmission_metadata.get("available")),
            "comparison_enabled": bool(
                transmission_metadata.get("comparison_enabled", False)
            ),
            "interval_count": len(transmission_segments),
            "active_seconds": round(transmission_seconds, 3),
            "active_percent": round(100.0 * transmission_seconds / duration_seconds, 3)
            if duration_seconds
            else 0.0,
            "open_event_count": transmission_metadata.get("open_event_count", 0),
            "close_event_count": transmission_metadata.get("close_event_count", 0),
        },
        "detectors": detectors,
        "transcription": {
            "status": transcription.get("status", "disabled"),
            "model": transcription.get("model"),
            "runtime_seconds": transcription.get("runtime_seconds", 0.0),
            "segment_count": len(transcription.get("segments", [])),
            "evidence_segment_count": transcription.get("evidence_segment_count", 0),
            "text_preview": str(transcription.get("text", ""))[:500],
            "error_summary": (
                str(transcription.get("error", "")).splitlines()[0]
                if transcription.get("error")
                else None
            ),
        },
        "timeline": timeline_summary,
        "review_clip_count": review_count,
        "partial": bool(failed or transcription.get("status") in {"error", "blocked"}),
        "warnings": warnings,
    }


def render_summary_text(summary: dict[str, Any]) -> str:
    lines = [
        "Kraken Relay VAD — recording summary",
        "=" * 38,
        f"Recording: {summary['source_recording']}",
        f"Duration:  {_format_duration(float(summary['duration_seconds']))}",
        f"Audio start: {summary['recording_start_time']}",
        "",
    ]
    alignment = summary["journal_alignment"]
    if alignment.get("status") == "skipped":
        lines.append("Journal: skipped")
    else:
        lines.extend(
            [
                "Journal alignment:",
                f"  Total log shift: {float(alignment.get('total_offset_seconds', 0.0)):+.3f} s",
                f"  Automatic estimate: {alignment.get('confidence', 'N/A')}",
                f"  Applied automatically: {'yes' if alignment.get('auto_applied') else 'no'}",
            ]
        )
    kraken = summary["kraken_transmissions"]
    lines.extend(
        [
            "",
            "Kraken transmission windows:",
            f"  Intervals: {kraken['interval_count']}",
            f"  Active time: {_format_duration(float(kraken['active_seconds']))} ({float(kraken['active_percent']):.1f}%)",
            f"  Used for comparison: {'yes' if kraken['comparison_enabled'] else 'no'}",
            "",
            "VAD detectors:",
        ]
    )
    for name, detector in summary["detectors"].items():
        if detector["status"] == "ok":
            lines.append(
                f"  {name:<9} {detector['segment_count']:>5} segments, "
                f"{_format_duration(float(detector['speech_seconds'])):>9} speech "
                f"({float(detector['speech_percent']):5.1f}%)"
            )
        else:
            lines.append(f"  {name:<9} FAILED — {detector['error_summary']}")
    transcription = summary.get("transcription", {})
    lines.extend(
        [
            "",
            "Whisper transcription evidence:",
            f"  Status: {str(transcription.get('status', 'disabled')).upper()}",
            f"  Model: {transcription.get('model') or 'not loaded'}",
            f"  Word-evidence segments: {int(transcription.get('evidence_segment_count', 0))}",
        ]
    )
    if transcription.get("text_preview"):
        lines.append(f"  Preview: {transcription['text_preview']}")
    lines.extend(
        [
            "",
            f"Review clips: {summary['review_clip_count']}",
            "",
        ]
    )
    if summary.get("warnings"):
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in summary["warnings"])
    else:
        lines.append("Warnings: none")
    lines.extend(
        [
            "",
            "These are candidate labels for evaluation, not ground truth.",
        ]
    )
    return "\n".join(lines) + "\n"


def _format_duration(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"
