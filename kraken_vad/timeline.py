from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .models import SCHEMA_VERSION, RawSegment, SpeechSegment, isoformat_millis


@dataclass(slots=True)
class SegmentCursor:
    segments: list[RawSegment]
    index: int = 0

    def decision(
        self, frame_start: float, frame_end: float
    ) -> tuple[bool, float | None]:
        while (
            self.index < len(self.segments)
            and self.segments[self.index].end <= frame_start
        ):
            self.index += 1
        index = self.index
        confidences: list[float] = []
        active = False
        while index < len(self.segments) and self.segments[index].start < frame_end:
            segment = self.segments[index]
            if segment.end > frame_start:
                active = True
                if segment.confidence is not None:
                    confidences.append(segment.confidence)
            index += 1
        confidence = sum(confidences) / len(confidences) if confidences else None
        return active, confidence


def iter_timeline_frames(
    duration_seconds: float,
    frame_ms: int,
    detector_segments: dict[str, list[SpeechSegment]],
    requested_detectors: list[str],
    baseline_segments: list[RawSegment],
    baseline_available: bool,
    recording_start: datetime,
    transcript_checked_segments: list[RawSegment] | None = None,
    transcript_evidence_segments: list[RawSegment] | None = None,
) -> Iterable[dict[str, Any]]:
    frame_seconds = frame_ms / 1000.0
    frame_count = math.ceil(duration_seconds / frame_seconds)
    cursors = {
        name: SegmentCursor(sorted(segments, key=lambda item: item.start))
        for name, segments in detector_segments.items()
    }
    baseline_cursor = SegmentCursor(
        sorted(baseline_segments, key=lambda item: item.start)
    )
    transcript_checked_cursor = SegmentCursor(
        sorted(transcript_checked_segments or [], key=lambda item: item.start)
    )
    transcript_evidence_cursor = SegmentCursor(
        sorted(transcript_evidence_segments or [], key=lambda item: item.start)
    )
    successful = list(detector_segments)
    detector_count = len(successful)
    requested_detector_count = len(requested_detectors)

    for frame_index in range(frame_count):
        start = frame_index * frame_seconds
        end = min(duration_seconds, start + frame_seconds)
        decisions: dict[str, bool | None] = {}
        confidences: dict[str, float | None] = {}
        votes = 0
        for name in requested_detectors:
            cursor = cursors.get(name)
            if cursor is None:
                decisions[name] = None
                confidences[name] = None
                continue
            active, confidence = cursor.decision(start, end)
            decisions[name] = active
            confidences[name] = confidence
            votes += int(active)

        classification, agreement = classify_votes(votes, detector_count)
        only_one_speech = detector_count >= 2 and votes == 1
        only_one_absent = detector_count >= 2 and votes == detector_count - 1
        strong_disagreement = detector_count >= 2 and 0 < votes < detector_count
        baseline, _ = baseline_cursor.decision(start, end)
        baseline_value: bool | None = baseline if baseline_available else None
        majority: bool | None
        if detector_count == 0 or votes * 2 == detector_count:
            majority = None
        else:
            majority = votes * 2 > detector_count
        baseline_disagrees = (
            baseline_value is not None
            and majority is not None
            and baseline_value != majority
        )
        whisper_checked, _ = transcript_checked_cursor.decision(start, end)
        whisper_word_evidence, _ = transcript_evidence_cursor.decision(start, end)
        yield {
            "schema_version": SCHEMA_VERSION,
            "frame_index": frame_index,
            "start_offset_seconds": round(start, 6),
            "end_offset_seconds": round(end, 6),
            "start_wall_clock_time": isoformat_millis(
                recording_start + timedelta(seconds=start)
            ),
            "end_wall_clock_time": isoformat_millis(
                recording_start + timedelta(seconds=end)
            ),
            "detector_decisions": decisions,
            "detector_confidences": confidences,
            "speech_votes": votes,
            "detector_count": detector_count,
            "requested_detector_count": requested_detector_count,
            "complete_detector_coverage": detector_count == requested_detector_count,
            "classification": classification,
            "agreement_fraction": agreement,
            "only_one_detector_speech": only_one_speech,
            "only_one_detector_absent": only_one_absent,
            "strong_disagreement": strong_disagreement,
            "kraken_transmission_active": baseline_value,
            # Compatibility alias retained for v1 readers.
            "kraken_threshold_speech": baseline_value,
            "kraken_disagrees_with_majority": baseline_disagrees,
            # Whisper remains supporting evidence and never increments speech_votes.
            "whisper_checked": whisper_checked,
            "whisper_word_evidence": whisper_word_evidence,
            # A missing transcript is weak evidence: noise, callsigns, and clipped
            # repeater speech are all hard for Whisper.  Only positive words found
            # where the VAD majority says silence are promoted to disagreement.
            "whisper_disagrees_with_vad_majority": bool(
                whisper_word_evidence and majority is False
            ),
            "whisper_no_words_in_vad_speech": bool(
                whisper_checked and majority is True and not whisper_word_evidence
            ),
        }


def classify_votes(votes: int, detector_count: int) -> tuple[str, float | None]:
    if detector_count == 0:
        return "NO_DETECTORS", None
    agreement = max(votes, detector_count - votes) / detector_count
    if votes == detector_count:
        return "ALL_SPEECH", agreement
    if votes == 0:
        return "ALL_NON_SPEECH", agreement
    if votes * 2 > detector_count:
        return "MOST_SPEECH", agreement
    if votes * 2 < detector_count:
        return "MOST_NON_SPEECH", agreement
    return "SPLIT", agreement


def _run_signature(frame: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(frame["detector_decisions"].items()),
        frame["classification"],
        frame["speech_votes"],
        frame["detector_count"],
        frame["requested_detector_count"],
        frame["only_one_detector_speech"],
        frame["only_one_detector_absent"],
        frame["strong_disagreement"],
        frame["kraken_transmission_active"],
        frame["kraken_disagrees_with_majority"],
        frame.get("whisper_checked", False),
        frame.get("whisper_word_evidence", False),
        frame.get("whisper_disagrees_with_vad_majority", False),
        frame.get("whisper_no_words_in_vad_speech", False),
    )


def write_combined_timeline(
    path: Path,
    frames: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream the large frame timeline and retain only collapsed runs in RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    runs: list[dict[str, Any]] = []
    classification_counts: dict[str, int] = {}
    whisper_checked_frames = 0
    whisper_evidence_frames = 0
    current: dict[str, Any] | None = None
    current_signature: tuple[Any, ...] | None = None
    frame_count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(json.dumps(frame, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            frame_count += 1
            classification = frame["classification"]
            classification_counts[classification] = (
                classification_counts.get(classification, 0) + 1
            )
            whisper_checked_frames += int(bool(frame.get("whisper_checked")))
            whisper_evidence_frames += int(bool(frame.get("whisper_word_evidence")))
            signature = _run_signature(frame)
            if current is not None and signature == current_signature:
                current["end_offset_seconds"] = frame["end_offset_seconds"]
                current["end_wall_clock_time"] = frame["end_wall_clock_time"]
                current["frame_count"] += 1
                continue
            if current is not None:
                runs.append(current)
            current = {
                "start_offset_seconds": frame["start_offset_seconds"],
                "end_offset_seconds": frame["end_offset_seconds"],
                "start_wall_clock_time": frame["start_wall_clock_time"],
                "end_wall_clock_time": frame["end_wall_clock_time"],
                "frame_count": 1,
                "detector_decisions": frame["detector_decisions"],
                "speech_votes": frame["speech_votes"],
                "detector_count": frame["detector_count"],
                "requested_detector_count": frame["requested_detector_count"],
                "complete_detector_coverage": frame["complete_detector_coverage"],
                "classification": frame["classification"],
                "agreement_fraction": frame["agreement_fraction"],
                "only_one_detector_speech": frame["only_one_detector_speech"],
                "only_one_detector_absent": frame["only_one_detector_absent"],
                "strong_disagreement": frame["strong_disagreement"],
                "kraken_transmission_active": frame["kraken_transmission_active"],
                "kraken_threshold_speech": frame["kraken_threshold_speech"],
                "kraken_disagrees_with_majority": frame[
                    "kraken_disagrees_with_majority"
                ],
                "whisper_checked": frame.get("whisper_checked", False),
                "whisper_word_evidence": frame.get("whisper_word_evidence", False),
                "whisper_disagrees_with_vad_majority": frame.get(
                    "whisper_disagrees_with_vad_majority", False
                ),
                "whisper_no_words_in_vad_speech": frame.get(
                    "whisper_no_words_in_vad_speech", False
                ),
            }
            current_signature = signature
    if current is not None:
        runs.append(current)
    os.replace(temporary, path)
    return runs, {
        "frame_count": frame_count,
        "run_count": len(runs),
        "classification_frame_counts": classification_counts,
        "whisper_checked_frame_count": whisper_checked_frames,
        "whisper_word_evidence_frame_count": whisper_evidence_frames,
    }
