from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import RawSegment


@dataclass(slots=True)
class AlignmentEstimate:
    available: bool
    suggested_shift_seconds: float = 0.0
    confidence: str = "LOW"
    score: float | None = None
    zero_shift_score: float | None = None
    improvement_over_zero: float | None = None
    peak_margin: float | None = None
    reference: str | None = None
    interval_count: int = 0
    reason: str | None = None
    diagnostics: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "suggested_shift_seconds": round(self.suggested_shift_seconds, 3),
            "confidence": self.confidence,
            "score": _rounded(self.score),
            "zero_shift_score": _rounded(self.zero_shift_score),
            "improvement_over_zero": _rounded(self.improvement_over_zero),
            "peak_margin": _rounded(self.peak_margin),
            "reference": self.reference,
            "transmission_interval_count": self.interval_count,
            "reason": self.reason,
            "reference_diagnostics": self.diagnostics or [],
        }


def estimate_journal_alignment(
    duration_seconds: float,
    transmission_segments: list[RawSegment],
    activity_references: dict[str, list[RawSegment]],
    search_seconds: float = 60.0,
    step_seconds: float = 0.1,
) -> AlignmentEstimate:
    """Estimate a constant log-to-audio shift using binary-state correlation.

    Positive shifts move journal events later on the audio timeline; negative
    shifts move them earlier. The result is deliberately confidence-gated by
    the caller because repeater hiss can make any one activity reference noisy.
    """
    if duration_seconds <= 0 or not transmission_segments:
        return AlignmentEstimate(
            available=False,
            reason="No reconstructed Kraken transmission intervals were available.",
        )
    if step_seconds <= 0 or search_seconds < 0:
        raise ValueError("Alignment search and step must be non-negative/positive.")

    frame_count = max(1, math.ceil(duration_seconds / step_seconds))
    transmission_mask = _segments_to_mask(
        transmission_segments, frame_count, step_seconds
    )
    transmission_fraction = float(np.mean(transmission_mask))
    if transmission_fraction <= 0.001 or transmission_fraction >= 0.999:
        return AlignmentEstimate(
            available=False,
            interval_count=len(transmission_segments),
            reason=(
                "Kraken transmission state was nearly constant, so a clock shift "
                "could not be estimated safely."
            ),
        )

    maximum_shift_frames = round(search_seconds / step_seconds)
    shift_frames = range(-maximum_shift_frames, maximum_shift_frames + 1)
    diagnostics: list[dict[str, Any]] = []
    candidates: list[tuple[float, str, int, float, float]] = []

    for name, segments in activity_references.items():
        if not segments:
            continue
        reference_mask = _segments_to_mask(segments, frame_count, step_seconds)
        activity_fraction = float(np.mean(reference_mask))
        if activity_fraction <= 0.001 or activity_fraction >= 0.999:
            diagnostics.append(
                {
                    "reference": name,
                    "usable": False,
                    "activity_fraction": round(activity_fraction, 6),
                    "reason": "Activity state was nearly constant.",
                }
            )
            continue

        scored = [
            (_matthews(reference_mask, _shift_mask(transmission_mask, shift)), shift)
            for shift in shift_frames
        ]
        best_score, best_shift = max(scored, key=lambda item: item[0])
        zero_score = next(score for score, shift in scored if shift == 0)
        exclusion_frames = max(1, round(2.0 / step_seconds))
        distant_scores = [
            score
            for score, shift in scored
            if abs(shift - best_shift) > exclusion_frames
        ]
        second_score = max(distant_scores) if distant_scores else best_score
        peak_margin = best_score - second_score
        diagnostics.append(
            {
                "reference": name,
                "usable": True,
                "activity_fraction": round(activity_fraction, 6),
                "best_shift_seconds": round(best_shift * step_seconds, 3),
                "score": round(best_score, 6),
                "zero_shift_score": round(zero_score, 6),
                "peak_margin": round(peak_margin, 6),
            }
        )
        candidates.append((best_score, name, best_shift, zero_score, peak_margin))

    if not candidates:
        return AlignmentEstimate(
            available=False,
            interval_count=len(transmission_segments),
            reason="No non-constant audio activity reference was available.",
            diagnostics=diagnostics,
        )

    best_score, reference, best_shift, zero_score, peak_margin = max(
        candidates, key=lambda item: item[0]
    )
    shift_seconds = best_shift * step_seconds
    if abs(shift_seconds) < step_seconds:
        shift_seconds = 0.0
    at_boundary = maximum_shift_frames > 0 and abs(best_shift) == maximum_shift_frames
    confidence = _alignment_confidence(
        score=best_score,
        peak_margin=peak_margin,
        interval_count=len(transmission_segments),
        at_boundary=at_boundary,
    )
    reason = None
    if at_boundary:
        reason = "The best shift landed at the search boundary."
    elif confidence == "LOW":
        reason = (
            "Audio/log correlation was too weak or ambiguous to apply automatically."
        )

    return AlignmentEstimate(
        available=True,
        suggested_shift_seconds=shift_seconds,
        confidence=confidence,
        score=best_score,
        zero_shift_score=zero_score,
        improvement_over_zero=best_score - zero_score,
        peak_margin=peak_margin,
        reference=reference,
        interval_count=len(transmission_segments),
        reason=reason,
        diagnostics=diagnostics,
    )


def confidence_at_least(actual: str, minimum: str) -> bool:
    rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    return rank.get(actual.upper(), -1) >= rank.get(minimum.upper(), 1)


def _segments_to_mask(
    segments: list[RawSegment], frame_count: int, step_seconds: float
) -> np.ndarray:
    mask = np.zeros(frame_count, dtype=np.bool_)
    for segment in segments:
        start = max(0, math.floor(segment.start / step_seconds))
        end = min(frame_count, math.ceil(segment.end / step_seconds))
        if end > start:
            mask[start:end] = True
    return mask


def _shift_mask(mask: np.ndarray, frames: int) -> np.ndarray:
    shifted = np.zeros_like(mask)
    if frames == 0:
        shifted[:] = mask
    elif frames > 0 and frames < len(mask):
        shifted[frames:] = mask[:-frames]
    elif frames < 0 and -frames < len(mask):
        shifted[:frames] = mask[-frames:]
    return shifted


def _matthews(reference: np.ndarray, candidate: np.ndarray) -> float:
    tp = int(np.count_nonzero(reference & candidate))
    tn = int(np.count_nonzero(~reference & ~candidate))
    fp = int(np.count_nonzero(~reference & candidate))
    fn = int(np.count_nonzero(reference & ~candidate))
    denominator = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denominator == 0:
        return -1.0
    return ((tp * tn) - (fp * fn)) / denominator


def _alignment_confidence(
    score: float, peak_margin: float, interval_count: int, at_boundary: bool
) -> str:
    if at_boundary or interval_count < 2:
        return "LOW"
    if score >= 0.35 and peak_margin >= 0.01 and interval_count >= 5:
        return "HIGH"
    if score >= 0.12 and peak_margin >= 0.003:
        return "MEDIUM"
    return "LOW"


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(float(value), 6)
