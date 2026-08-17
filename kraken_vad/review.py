from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .audio import extract_wav_clip
from .models import SCHEMA_VERSION, JournalEntry, SpeechSegment, isoformat_millis
from .util import write_json


@dataclass(slots=True)
class ReviewCandidate:
    start: float
    end: float
    reasons: list[str]
    score: int
    evidence: list[dict[str, Any]] = field(default_factory=list)


def generate_review_artifacts(
    source: Path,
    review_directory: Path,
    duration_seconds: float,
    recording_start: datetime,
    timeline_runs: list[dict[str, Any]],
    detector_segments: dict[str, list[SpeechSegment]],
    pseudo_labels: dict[str, Any],
    journal_entries: list[JournalEntry],
    padding_seconds: float,
    max_clip_seconds: float,
    max_clips: int,
    short_burst_ms: int,
    long_pause_ms: int,
    confidence_margin: float,
    ambiguous_ending_spread_ms: int,
    progress: Callable[[int, int], None] | None = None,
    transcript_segments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    transcript_segments = transcript_segments or []
    review_directory.mkdir(parents=True, exist_ok=True)
    candidates = collect_candidates(
        timeline_runs=timeline_runs,
        detector_segments=detector_segments,
        pseudo_labels=pseudo_labels,
        journal_entries=journal_entries,
        short_burst_ms=short_burst_ms,
        long_pause_ms=long_pause_ms,
        confidence_margin=confidence_margin,
        ambiguous_ending_spread_ms=ambiguous_ending_spread_ms,
    )
    clips = prepare_clip_windows(
        candidates,
        duration_seconds=duration_seconds,
        padding_seconds=padding_seconds,
        max_clip_seconds=max_clip_seconds,
        max_clips=max_clips,
    )
    index_entries: list[dict[str, Any]] = []
    for index, clip in enumerate(clips, start=1):
        stem = f"review_{index:04d}"
        wav_path = review_directory / f"{stem}.wav"
        json_path = review_directory / f"{stem}.json"
        extract_wav_clip(source, wav_path, clip.start, clip.end)
        nearby_journal = [
            entry.to_dict()
            for entry in journal_entries
            if clip.start <= entry.offset_seconds <= clip.end
        ]
        overlapping_segments = {
            detector: [
                {
                    "start_offset_seconds": round(segment.start, 6),
                    "end_offset_seconds": round(segment.end, 6),
                    "confidence": segment.confidence,
                }
                for segment in segments
                if segment.end > clip.start and segment.start < clip.end
            ]
            for detector, segments in detector_segments.items()
        }
        nearby_transcript = [
            item
            for item in transcript_segments
            if float(item.get("end_offset_seconds", 0)) > clip.start
            and float(item.get("start_offset_seconds", 0)) < clip.end
        ]
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "clip": wav_path.name,
            "source_recording": source.name,
            "start_offset_seconds": round(clip.start, 6),
            "end_offset_seconds": round(clip.end, 6),
            "duration_seconds": round(clip.end - clip.start, 6),
            "start_wall_clock_time": isoformat_millis(
                recording_start + timedelta(seconds=clip.start)
            ),
            "end_wall_clock_time": isoformat_millis(
                recording_start + timedelta(seconds=clip.end)
            ),
            "selection_reasons": sorted(set(clip.reasons)),
            "selection_score": clip.score,
            "evidence": clip.evidence,
            "detector_segments": overlapping_segments,
            "whisper_transcript_segments": nearby_transcript,
            "journal_events": nearby_journal,
        }
        write_json(json_path, metadata)
        index_entries.append(metadata)
        if progress:
            progress(index, len(clips))
    write_json(
        review_directory / "index.json",
        {
            "schema_version": SCHEMA_VERSION,
            "clip_count": len(index_entries),
            "clips": [
                {
                    "clip": item["clip"],
                    "start_offset_seconds": item["start_offset_seconds"],
                    "end_offset_seconds": item["end_offset_seconds"],
                    "selection_reasons": item["selection_reasons"],
                }
                for item in index_entries
            ],
        },
    )
    return index_entries


def collect_candidates(
    timeline_runs: list[dict[str, Any]],
    detector_segments: dict[str, list[SpeechSegment]],
    pseudo_labels: dict[str, Any],
    journal_entries: list[JournalEntry],
    short_burst_ms: int,
    long_pause_ms: int,
    confidence_margin: float,
    ambiguous_ending_spread_ms: int,
) -> list[ReviewCandidate]:
    candidates: list[ReviewCandidate] = []
    for run in timeline_runs:
        start = float(run["start_offset_seconds"])
        end = float(run["end_offset_seconds"])
        reasons: list[str] = []
        score = 0
        if run.get("strong_disagreement"):
            reasons.append("vad_model_disagreement")
            score = max(score, 60)
        if run.get("only_one_detector_speech"):
            reasons.append("only_one_detector_sees_speech")
            score = max(score, 75)
        if run.get("only_one_detector_absent"):
            reasons.append("only_one_detector_misses_speech")
            score = max(score, 70)
        if run.get("kraken_disagrees_with_majority"):
            reasons.append("kraken_transmission_disagrees_with_vad_majority")
            score = max(score, 85)
        if run.get("whisper_disagrees_with_vad_majority"):
            reasons.append("whisper_word_evidence_disagrees_with_vad_majority")
            score = max(score, 80)
        if reasons:
            candidates.append(
                ReviewCandidate(
                    start=start,
                    end=end,
                    reasons=reasons,
                    score=score,
                    evidence=[
                        {
                            "kind": "timeline_run",
                            "detector_decisions": run["detector_decisions"],
                            "classification": run["classification"],
                        }
                    ],
                )
            )

    short_limit = short_burst_ms / 1000.0
    for detector, segments in detector_segments.items():
        for segment in segments:
            if segment.duration <= short_limit + 1e-9:
                candidates.append(
                    ReviewCandidate(
                        start=segment.start,
                        end=segment.end,
                        reasons=["unusually_short_speech_burst"],
                        score=45,
                        evidence=[
                            {
                                "kind": "detector_segment",
                                "detector": detector,
                                "duration_seconds": segment.duration,
                            }
                        ],
                    )
                )
            threshold = segment.metadata.get("threshold")
            if threshold is None:
                threshold = segment.metadata.get("onset")
            if (
                segment.confidence is not None
                and threshold is not None
                and abs(float(segment.confidence) - float(threshold))
                <= confidence_margin
            ):
                candidates.append(
                    ReviewCandidate(
                        start=segment.start,
                        end=segment.end,
                        reasons=["model_confidence_near_threshold"],
                        score=50,
                        evidence=[
                            {
                                "kind": "near_threshold",
                                "detector": detector,
                                "confidence": segment.confidence,
                                "threshold": threshold,
                            }
                        ],
                    )
                )

    long_pause = long_pause_ms / 1000.0
    for label in pseudo_labels.get("labels", []):
        if (
            label.get("label") == "CANDIDATE_PAUSE"
            and label.get("duration_seconds", 0) >= long_pause
        ):
            candidates.append(
                ReviewCandidate(
                    start=float(label["start_offset_seconds"]),
                    end=float(label["end_offset_seconds"]),
                    reasons=["unusually_long_internal_pause"],
                    score=55,
                    evidence=[
                        {"kind": "pseudo_label", "quality": label.get("quality")}
                    ],
                )
            )

    for entry in journal_entries:
        event_types = {event.get("event_type") for event in entry.inferred_events}
        if "TIMEOUT_TOT" in event_types:
            candidates.append(
                ReviewCandidate(
                    start=entry.offset_seconds - 0.1,
                    end=entry.offset_seconds + 0.1,
                    reasons=["activity_around_timeout_tot_event"],
                    score=100,
                    evidence=[
                        {
                            "kind": "journal_event",
                            "offset_seconds": entry.offset_seconds,
                            "message": entry.message,
                        }
                    ],
                )
            )

    candidates.extend(
        _ambiguous_ending_candidates(detector_segments, ambiguous_ending_spread_ms)
    )
    return candidates


def _ambiguous_ending_candidates(
    detector_segments: dict[str, list[SpeechSegment]], spread_ms: int
) -> list[ReviewCandidate]:
    endings = sorted(
        (segment.end, detector)
        for detector, segments in detector_segments.items()
        for segment in segments
    )
    if not endings:
        return []
    groups: list[list[tuple[float, str]]] = [[endings[0]]]
    for ending in endings[1:]:
        if ending[0] - groups[-1][0][0] <= 1.0:
            groups[-1].append(ending)
        else:
            groups.append([ending])
    minimum_spread = spread_ms / 1000.0
    result: list[ReviewCandidate] = []
    for group in groups:
        detectors = {detector for _, detector in group}
        spread = group[-1][0] - group[0][0]
        if len(detectors) >= 2 and spread >= minimum_spread:
            result.append(
                ReviewCandidate(
                    start=group[0][0],
                    end=group[-1][0],
                    reasons=["ambiguous_speech_ending"],
                    score=65,
                    evidence=[
                        {
                            "kind": "detector_end_spread",
                            "spread_seconds": spread,
                            "endings": [
                                {"detector": detector, "offset_seconds": offset}
                                for offset, detector in group
                            ],
                        }
                    ],
                )
            )
    return result


def prepare_clip_windows(
    candidates: list[ReviewCandidate],
    duration_seconds: float,
    padding_seconds: float,
    max_clip_seconds: float,
    max_clips: int,
) -> list[ReviewCandidate]:
    expanded: list[ReviewCandidate] = []
    for candidate in candidates:
        start = max(0.0, candidate.start - padding_seconds)
        end = min(duration_seconds, candidate.end + padding_seconds)
        if end <= start:
            continue
        if end - start <= max_clip_seconds:
            expanded.append(
                ReviewCandidate(
                    start,
                    end,
                    list(candidate.reasons),
                    candidate.score,
                    list(candidate.evidence),
                )
            )
            continue
        # A long disagreement should produce a representative excerpt, not
        # hundreds of contiguous clips covering an entire net.
        midpoint = (start + end) / 2.0
        window_start = max(start, midpoint - max_clip_seconds / 2.0)
        window_end = min(end, window_start + max_clip_seconds)
        window_start = max(start, window_end - max_clip_seconds)
        expanded.append(
            ReviewCandidate(
                window_start,
                window_end,
                [*candidate.reasons, "representative_excerpt_of_long_region"],
                candidate.score,
                [
                    *candidate.evidence,
                    {
                        "kind": "representative_excerpt",
                        "source_region_start": candidate.start,
                        "source_region_end": candidate.end,
                    },
                ],
            )
        )

    expanded.sort(key=lambda item: (item.start, item.end))
    merged: list[ReviewCandidate] = []
    for candidate in expanded:
        if (
            merged
            and candidate.start <= merged[-1].end
            and max(merged[-1].end, candidate.end) - merged[-1].start
            <= max_clip_seconds
        ):
            current = merged[-1]
            current.end = max(current.end, candidate.end)
            current.reasons.extend(candidate.reasons)
            current.evidence.extend(candidate.evidence)
            current.score = max(current.score, candidate.score)
        else:
            merged.append(candidate)

    if len(merged) > max_clips:
        selected = sorted(merged, key=lambda item: (-item.score, item.start))[
            :max_clips
        ]
        merged = sorted(selected, key=lambda item: item.start)
    return merged
