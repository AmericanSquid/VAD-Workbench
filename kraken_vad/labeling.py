from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .models import SCHEMA_VERSION, isoformat_millis


def generate_pseudo_labels(
    timeline_runs: list[dict[str, Any]],
    recording_start: datetime,
    pause_max_ms: int,
) -> dict[str, Any]:
    labels: list[dict[str, Any]] = []
    for run in timeline_runs:
        detector_count = int(run["detector_count"])
        requested_detector_count = int(
            run.get("requested_detector_count", detector_count)
        )
        votes = int(run["speech_votes"])
        if detector_count == 0 or votes * 2 == detector_count:
            label = "UNRESOLVED"
            quality = "REVIEW"
        elif votes * 2 > detector_count:
            label = "SPEECH"
            quality = "HIGH" if votes == detector_count else "MEDIUM"
        else:
            label = "NON_SPEECH"
            quality = "HIGH" if votes == 0 else "MEDIUM"
        if detector_count < requested_detector_count:
            quality = "REVIEW"
        if run.get("kraken_disagrees_with_majority"):
            quality = "REVIEW"
        if run.get("whisper_word_evidence") and label == "NON_SPEECH":
            quality = "REVIEW"
        labels.append(
            {
                "label": label,
                "quality": quality,
                "source": "multi_vad_consensus",
                "start_offset_seconds": run["start_offset_seconds"],
                "end_offset_seconds": run["end_offset_seconds"],
                "duration_seconds": round(
                    run["end_offset_seconds"] - run["start_offset_seconds"], 6
                ),
                "detector_decisions": run["detector_decisions"],
                "speech_votes": votes,
                "detector_count": detector_count,
                "requested_detector_count": requested_detector_count,
                "complete_detector_coverage": detector_count
                == requested_detector_count,
                "kraken_transmission_active": run.get(
                    "kraken_transmission_active",
                    run.get("kraken_threshold_speech"),
                ),
                "kraken_transmission_conflict": bool(
                    run.get("kraken_disagrees_with_majority")
                ),
                "whisper_checked": bool(run.get("whisper_checked")),
                "whisper_word_evidence": bool(run.get("whisper_word_evidence")),
            }
        )

    labels = _merge_compatible_labels(labels)
    maximum_pause = pause_max_ms / 1000.0
    for index in range(1, len(labels) - 1):
        previous = labels[index - 1]
        current = labels[index]
        following = labels[index + 1]
        if (
            current["label"] == "NON_SPEECH"
            and current["duration_seconds"] <= maximum_pause + 1e-9
            and previous["label"] == "SPEECH"
            and following["label"] == "SPEECH"
        ):
            current["label"] = "CANDIDATE_PAUSE"
            current["source"] = "multi_vad_internal_gap_heuristic"
            current["note"] = (
                "Short ensemble non-speech gap bounded by ensemble speech."
            )

    for label in labels:
        start = float(label["start_offset_seconds"])
        end = float(label["end_offset_seconds"])
        label["start_wall_clock_time"] = isoformat_millis(
            recording_start + timedelta(seconds=start)
        )
        label["end_wall_clock_time"] = isoformat_millis(
            recording_start + timedelta(seconds=end)
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "disclaimer": (
            "These are preliminary pseudo-labels produced by model agreement and heuristics. "
            "They are not ground truth."
        ),
        "pause_max_ms": pause_max_ms,
        "label_count": len(labels),
        "labels": labels,
    }


def _merge_compatible_labels(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not labels:
        return []
    merged = [dict(labels[0])]
    for label in labels[1:]:
        current = merged[-1]
        compatibility = current["label"] == label["label"]
        if not compatibility:
            merged.append(dict(label))
            continue
        current["end_offset_seconds"] = label["end_offset_seconds"]
        current["duration_seconds"] = round(
            current["end_offset_seconds"] - current["start_offset_seconds"], 6
        )
        current["detector_decisions"] = _summarize_decisions(
            current["detector_decisions"], label["detector_decisions"]
        )
        current["quality"] = _worst_quality(current["quality"], label["quality"])
        current["complete_detector_coverage"] = bool(
            current["complete_detector_coverage"]
            and label["complete_detector_coverage"]
        )
        current["kraken_transmission_conflict"] = bool(
            current["kraken_transmission_conflict"]
            or label["kraken_transmission_conflict"]
        )
        if current["kraken_transmission_active"] != label["kraken_transmission_active"]:
            current["kraken_transmission_active"] = "MIXED"
        current["whisper_checked"] = bool(
            current.get("whisper_checked") or label.get("whisper_checked")
        )
        if current.get("whisper_word_evidence") != label.get("whisper_word_evidence"):
            current["whisper_word_evidence"] = "MIXED"
        previous_votes = current.get("speech_vote_range") or [
            current["speech_votes"],
            current["speech_votes"],
        ]
        current["speech_vote_range"] = [
            min(previous_votes[0], label["speech_votes"]),
            max(previous_votes[1], label["speech_votes"]),
        ]
        current["speech_votes"] = None
    return merged


def _summarize_decisions(
    first: dict[str, bool | None], second: dict[str, bool | None]
) -> dict[str, bool | str | None]:
    summary: dict[str, bool | str | None] = {}
    for detector in first.keys() | second.keys():
        left = first.get(detector)
        right = second.get(detector)
        summary[detector] = left if left == right else "MIXED"
    return summary


def _worst_quality(first: str, second: str) -> str:
    rank = {"HIGH": 0, "MEDIUM": 1, "REVIEW": 2}
    return first if rank[first] >= rank[second] else second
