from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "3.0"


def isoformat_millis(value: datetime) -> str:
    """ISO 8601 retaining journald and filename microsecond precision."""
    return value.isoformat(timespec="microseconds")


@dataclass(slots=True)
class RawSegment:
    """Detector output on the original recording time axis."""

    start: float
    end: float
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_offset_seconds": round(self.start, 6),
            "end_offset_seconds": round(self.end, 6),
            "duration_seconds": round(self.duration, 6),
            "confidence": None
            if self.confidence is None
            else round(float(self.confidence), 6),
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class SpeechSegment(RawSegment):
    detector: str = ""
    source_recording: str = ""

    def to_dict(self, recording_start: datetime) -> dict[str, Any]:
        # Explicit base call avoids the zero-argument super()/slots interaction
        # present in some Python dataclass versions.
        data = RawSegment.to_dict(self)
        data.update(
            {
                "detector": self.detector,
                "start_wall_clock_time": isoformat_millis(
                    recording_start + timedelta(seconds=self.start)
                ),
                "end_wall_clock_time": isoformat_millis(
                    recording_start + timedelta(seconds=self.end)
                ),
                "source_recording": self.source_recording,
            }
        )
        return data


@dataclass(slots=True)
class AudioInfo:
    path: Path
    duration_seconds: float
    format_name: str | None = None
    bit_rate: int | None = None
    source_sample_rate: int | None = None
    channels: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "duration_seconds": round(self.duration_seconds, 6),
            "format_name": self.format_name,
            "bit_rate": self.bit_rate,
            "source_sample_rate": self.source_sample_rate,
            "channels": self.channels,
        }


@dataclass(slots=True)
class PcmCacheInfo:
    path: Path
    sample_rate: int
    total_samples: int
    duration_seconds: float
    cache_hit: bool


@dataclass(slots=True)
class JournalEntry:
    timestamp: datetime
    offset_seconds: float
    message: str
    priority: int | None
    fields: dict[str, Any]
    inferred_events: list[dict[str, Any]] = field(default_factory=list)
    recording_relation: str = "inside_recording"
    raw_line: str | None = None
    original_offset_seconds: float | None = None
    alignment_offset_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "timestamp": isoformat_millis(self.timestamp),
            "original_offset_seconds": round(
                self.offset_seconds
                if self.original_offset_seconds is None
                else self.original_offset_seconds,
                6,
            ),
            "alignment_offset_seconds": round(self.alignment_offset_seconds, 6),
            "offset_seconds": round(self.offset_seconds, 6),
            "message": self.message,
            "priority": self.priority,
            "recording_relation": self.recording_relation,
            "inferred_events": self.inferred_events,
            "fields": self.fields,
            "raw_journal_line": self.raw_line,
        }


@dataclass(slots=True)
class DetectorRunResult:
    detector: str
    status: str
    runtime_seconds: float
    segments: list[SpeechSegment] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    python_executable: str | None = None

    def to_dict(self, recording_start: datetime) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "detector": self.detector,
            "status": self.status,
            "runtime_seconds": round(self.runtime_seconds, 3),
            "python_executable": self.python_executable,
            "config": self.config,
            "error": self.error,
            "segment_count": len(self.segments),
            "segments": [segment.to_dict(recording_start) for segment in self.segments],
        }


@dataclass(slots=True)
class ProgressEvent:
    kind: str
    message: str
    recording: str | None = None
    detector: str | None = None
    current: int | None = None
    total: int | None = None


@dataclass(slots=True)
class AnalysisResult:
    recording: Path
    output_directory: Path
    detector_results: dict[str, DetectorRunResult]
    review_clip_count: int
    partial: bool
    summary: dict[str, Any] = field(default_factory=dict)
