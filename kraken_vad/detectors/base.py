from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..models import RawSegment


class BaseDetector(ABC):
    name: str
    required_sample_rate: int = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @abstractmethod
    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        """Return segments on the original recording time axis."""

    def close(self) -> None:
        """Release model resources if an adapter needs explicit cleanup."""


def merge_segments(
    segments: Sequence[RawSegment],
    max_gap_seconds: float = 0.08,
) -> list[RawSegment]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda item: (item.start, item.end))
    merged: list[RawSegment] = []
    current = RawSegment(
        start=ordered[0].start,
        end=ordered[0].end,
        confidence=ordered[0].confidence,
        metadata=dict(ordered[0].metadata),
    )
    confidence_weight = current.duration if current.confidence is not None else 0.0
    confidence_total = (current.confidence or 0.0) * confidence_weight
    merged_count = 1

    for segment in ordered[1:]:
        if segment.start <= current.end + max_gap_seconds:
            current.end = max(current.end, segment.end)
            if segment.confidence is not None:
                weight = max(segment.duration, 1e-9)
                confidence_total += segment.confidence * weight
                confidence_weight += weight
            merged_count += 1
            continue
        if confidence_weight:
            current.confidence = confidence_total / confidence_weight
        if merged_count > 1:
            current.metadata = {**current.metadata, "merged_observations": merged_count}
        merged.append(current)
        current = RawSegment(
            start=segment.start,
            end=segment.end,
            confidence=segment.confidence,
            metadata=dict(segment.metadata),
        )
        confidence_weight = current.duration if current.confidence is not None else 0.0
        confidence_total = (current.confidence or 0.0) * confidence_weight
        merged_count = 1

    if confidence_weight:
        current.confidence = confidence_total / confidence_weight
    if merged_count > 1:
        current.metadata = {**current.metadata, "merged_observations": merged_count}
    merged.append(current)
    return merged


def probabilities_to_segments(
    probabilities: Sequence[float],
    frame_seconds: float,
    chunk_start_seconds: float,
    onset: float,
    offset: float,
    min_duration_on: float,
    min_duration_off: float,
    pad_onset: float = 0.0,
    pad_offset: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> list[RawSegment]:
    """Hysteresis, short-run filtering, and confidence aggregation."""
    if not probabilities:
        return []
    raw_ranges: list[tuple[int, int]] = []
    active = False
    start_index = 0
    for index, probability in enumerate(probabilities):
        if not active and probability >= onset:
            active = True
            start_index = index
        elif active and probability < offset:
            raw_ranges.append((start_index, index))
            active = False
    if active:
        raw_ranges.append((start_index, len(probabilities)))

    minimum_on_frames = max(1, math.ceil(min_duration_on / frame_seconds))
    filtered = [item for item in raw_ranges if item[1] - item[0] >= minimum_on_frames]
    if not filtered:
        return []

    maximum_gap_frames = max(0, math.floor(min_duration_off / frame_seconds + 1e-9))
    joined: list[tuple[int, int]] = [filtered[0]]
    for start, end in filtered[1:]:
        previous_start, previous_end = joined[-1]
        if start - previous_end <= maximum_gap_frames:
            joined[-1] = (previous_start, end)
        else:
            joined.append((start, end))

    result: list[RawSegment] = []
    for start, end in joined:
        confidence = float(np.mean(probabilities[start:end])) if end > start else None
        result.append(
            RawSegment(
                start=chunk_start_seconds + start * frame_seconds - pad_onset,
                end=chunk_start_seconds + end * frame_seconds + pad_offset,
                confidence=confidence,
                metadata=dict(metadata or {}),
            )
        )
    return merge_segments(result, max_gap_seconds=0.0)


def run_detector_on_pcm(
    detector: BaseDetector,
    pcm_path: Path,
    sample_rate: int,
    total_samples: int,
    chunk_seconds: float,
    overlap_seconds: float,
    merge_gap_seconds: float,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[RawSegment], float]:
    if sample_rate != detector.required_sample_rate:
        raise ValueError(
            f"{detector.name} requires {detector.required_sample_rate} Hz; got {sample_rate} Hz"
        )
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
        raise ValueError(
            "overlap_seconds must be non-negative and smaller than chunk_seconds"
        )

    available_samples = pcm_path.stat().st_size // 2
    total_samples = min(total_samples, available_samples)
    chunk_samples = max(1, round(chunk_seconds * sample_rate))
    step_samples = max(1, round((chunk_seconds - overlap_seconds) * sample_rate))
    if total_samples <= chunk_samples:
        starts = [0]
    else:
        starts = []
        start = 0
        while start + chunk_samples < total_samples:
            starts.append(start)
            start += step_samples
        # Give the recording end a full-size context window instead of a final
        # tiny chunk. The global merger removes the additional overlap.
        starts.append(max(0, total_samples - chunk_samples))
        starts = sorted({start for start in starts if start < total_samples})

    mapped = np.memmap(pcm_path, dtype="<i2", mode="r", shape=(available_samples,))
    collected: list[RawSegment] = []
    started = time.monotonic()
    try:
        for index, start_sample in enumerate(starts, start=1):
            end_sample = min(total_samples, start_sample + chunk_samples)
            # Only this chunk becomes float32 RAM. The hour-long cache stays memory mapped.
            samples = (
                np.asarray(mapped[start_sample:end_sample], dtype=np.float32) / 32768.0
            )
            chunk_start = start_sample / sample_rate
            chunk_end = end_sample / sample_rate
            detected = detector.detect_chunk(samples, sample_rate, chunk_start)
            for segment in detected:
                segment.start = max(chunk_start, segment.start, 0.0)
                segment.end = min(chunk_end, segment.end, total_samples / sample_rate)
                if segment.end > segment.start:
                    segment.metadata.setdefault("chunk_index", index)
                    collected.append(segment)
            if progress:
                progress(
                    {
                        "type": "progress",
                        "detector": detector.name,
                        "chunk_index": index,
                        "chunk_count": len(starts),
                        "audio_seconds_complete": min(
                            chunk_end, total_samples / sample_rate
                        ),
                        "audio_seconds_total": total_samples / sample_rate,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
    finally:
        detector.close()
        del mapped
    runtime = time.monotonic() - started
    return merge_segments(collected, max_gap_seconds=merge_gap_seconds), runtime
