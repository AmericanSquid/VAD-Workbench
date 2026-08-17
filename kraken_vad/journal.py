from __future__ import annotations

import importlib.resources
import json
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .models import JournalEntry, RawSegment
from .util import KrakenVadError, json_safe, load_json, require_timezone


@dataclass(slots=True)
class JournalPattern:
    name: str
    event_type: str
    regex: re.Pattern[str]
    baseline_action: str | None = None


def load_patterns(path: Path | None = None) -> list[JournalPattern]:
    if path:
        payload = load_json(path)
    else:
        resource = importlib.resources.files("kraken_vad").joinpath(
            "default_patterns.json"
        )
        payload = json.loads(resource.read_text(encoding="utf-8"))
    raw_patterns = payload.get("patterns") if isinstance(payload, dict) else None
    if not isinstance(raw_patterns, list):
        raise KrakenVadError(
            "Journal pattern configuration must contain a 'patterns' array."
        )

    compiled: list[JournalPattern] = []
    for index, raw in enumerate(raw_patterns):
        try:
            name = str(raw["name"])
            event_type = str(raw["event_type"])
            expression = str(raw["regex"])
            action = raw.get("baseline_action")
            if action not in {None, "open", "close"}:
                raise ValueError("baseline_action must be 'open' or 'close'")
            compiled.append(
                JournalPattern(
                    name=name,
                    event_type=event_type,
                    regex=re.compile(expression),
                    baseline_action=action,
                )
            )
        except (KeyError, TypeError, ValueError, re.error) as exc:
            raise KrakenVadError(
                f"Invalid journal pattern at index {index}: {exc}"
            ) from exc
    return compiled


def classify_message(
    message: str, patterns: Iterable[JournalPattern]
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for pattern in patterns:
        match = pattern.regex.search(message)
        if not match:
            continue
        event: dict[str, Any] = {
            "pattern": pattern.name,
            "event_type": pattern.event_type,
            "matched_text": match.group(0),
        }
        if pattern.baseline_action:
            event["baseline_action"] = pattern.baseline_action
        if match.groupdict():
            event["captures"] = {
                key: value
                for key, value in match.groupdict().items()
                if value is not None
            }
        matches.append(event)
    return matches


def query_journalctl(
    start: datetime,
    end: datetime,
    unit: str | None,
) -> list[str]:
    journalctl = shutil.which("journalctl")
    if not journalctl:
        raise KrakenVadError(
            "journalctl was not found. Use --skip-journal or provide --journal-file."
        )
    command = [
        journalctl,
        "--no-pager",
        "--all",
        "--output=json",
        f"--since=@{start.timestamp():.6f}",
        f"--until=@{end.timestamp():.6f}",
    ]
    if unit:
        command.extend(["--unit", unit])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise KrakenVadError(
            "journalctl query failed: " + (completed.stderr.strip() or "unknown error")
        )
    return completed.stdout.splitlines()


def load_journal_entries(
    recording_start: datetime,
    duration_seconds: float,
    pre_roll_seconds: float,
    post_roll_seconds: float,
    patterns: list[JournalPattern],
    unit: str | None = None,
    journal_file: Path | None = None,
    outside_mode: str = "include",
    naive_timezone: str = "America/New_York",
    timeline_offset_seconds: float = 0.0,
    alignment_search_seconds: float = 0.0,
) -> list[JournalEntry]:
    expansion = alignment_search_seconds + abs(timeline_offset_seconds)
    query_start = recording_start - timedelta(seconds=pre_roll_seconds + expansion)
    query_end = recording_start + timedelta(
        seconds=duration_seconds + post_roll_seconds + expansion
    )
    if journal_file:
        try:
            lines = journal_file.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError as exc:
            raise KrakenVadError(
                f"Could not read journal file {journal_file}: {exc}"
            ) from exc
    else:
        lines = query_journalctl(query_start, query_end, unit)

    timezone_for_naive = require_timezone(naive_timezone)
    entries: list[JournalEntry] = []
    for line in lines:
        if not line.strip():
            continue
        parsed = parse_journal_line(line, timezone_for_naive)
        if parsed is None:
            continue
        timestamp, message, priority, fields = parsed
        # Present journal wall clocks in the same zone as the recording while
        # retaining the exact instant and sub-second precision.
        timestamp = timestamp.astimezone(recording_start.tzinfo)
        if timestamp < query_start or timestamp > query_end:
            continue
        original_offset = (timestamp - recording_start).total_seconds()
        offset = original_offset + timeline_offset_seconds
        if offset < 0:
            relation = "before_recording"
        elif offset > duration_seconds:
            relation = "after_recording"
        else:
            relation = "inside_recording"
        if outside_mode == "exclude" and relation != "inside_recording":
            continue
        entries.append(
            JournalEntry(
                timestamp=timestamp,
                offset_seconds=offset,
                message=message,
                priority=priority,
                fields=fields,
                inferred_events=classify_message(message, patterns),
                recording_relation=relation,
                raw_line=line,
                original_offset_seconds=original_offset,
                alignment_offset_seconds=timeline_offset_seconds,
            )
        )
    entries.sort(key=lambda item: item.timestamp)
    return entries


def parse_journal_line(
    line: str, naive_timezone: Any
) -> tuple[datetime, str, int | None, dict[str, Any]] | None:
    """Parse journalctl JSONL, JSON-seq, or a timestamp-prefixed text export."""
    cleaned = line.lstrip("\x1e")
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return _parse_plain_journal_line(line, naive_timezone)
    if not isinstance(payload, dict):
        return None

    timestamp = _timestamp_from_fields(payload, naive_timezone)
    if timestamp is None:
        return None
    message_value = payload.get("MESSAGE", payload.get("message", ""))
    if isinstance(message_value, list) and all(
        isinstance(item, int) for item in message_value
    ):
        try:
            message = bytes(message_value).decode("utf-8", errors="replace")
        except ValueError:
            message = str(message_value)
    else:
        message = str(message_value)
    priority = _parse_priority(payload.get("PRIORITY", payload.get("priority")))
    return timestamp, message, priority, json_safe(payload)


PLAIN_TIMESTAMP = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}(?:T|\s)\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+(?P<message>.*)$"
)


def _parse_plain_journal_line(
    line: str, naive_timezone: Any
) -> tuple[datetime, str, int | None, dict[str, Any]] | None:
    match = PLAIN_TIMESTAMP.match(line)
    if not match:
        return None
    raw_timestamp = match.group("timestamp").replace(" ", "T", 1).replace(",", ".", 1)
    if raw_timestamp.endswith("Z"):
        raw_timestamp = raw_timestamp[:-1] + "+00:00"
    try:
        timestamp = datetime.fromisoformat(raw_timestamp)
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=naive_timezone)
    return (
        timestamp,
        match.group("message"),
        None,
        {"_RAW_LINE": line, "_PARSED_AS": "timestamp_prefixed_text"},
    )


def _timestamp_from_fields(
    payload: dict[str, Any], naive_timezone: Any
) -> datetime | None:
    for key in ("__REALTIME_TIMESTAMP", "_SOURCE_REALTIME_TIMESTAMP"):
        value = payload.get(key)
        if value is not None:
            try:
                return datetime.fromtimestamp(int(value) / 1_000_000, tz=UTC)
            except (TypeError, ValueError, OSError):
                pass
    for key in ("TIMESTAMP", "timestamp", "__CURSOR_TIMESTAMP"):
        value = payload.get(key)
        if not isinstance(value, str):
            continue
        normalized = value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            continue
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=naive_timezone)
    return None


def _parse_priority(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def apply_journal_timeline_offset(
    entries: list[JournalEntry],
    total_offset_seconds: float,
    duration_seconds: float,
) -> None:
    """Apply a log-to-audio shift while retaining each raw filename offset."""
    for entry in entries:
        original = (
            entry.offset_seconds
            if entry.original_offset_seconds is None
            else entry.original_offset_seconds
        )
        entry.original_offset_seconds = original
        entry.alignment_offset_seconds = total_offset_seconds
        entry.offset_seconds = original + total_offset_seconds
        if entry.offset_seconds < 0:
            entry.recording_relation = "before_recording"
        elif entry.offset_seconds > duration_seconds:
            entry.recording_relation = "after_recording"
        else:
            entry.recording_relation = "inside_recording"


def build_transmission_baseline(
    entries: list[JournalEntry], duration_seconds: float
) -> tuple[list[RawSegment], dict[str, Any]]:
    """Reconstruct Kraken transmission windows from configured state events."""
    intervals: list[RawSegment] = []
    active: bool | None = None
    start: float | None = None
    opening_event: dict[str, Any] | None = None
    event_count = 0
    state_transition_count = 0
    open_event_count = 0
    close_event_count = 0
    duplicate_open_count = 0
    duplicate_close_count = 0
    inferred_start_count = 0
    edge_inference_used = False
    close_event_types: Counter[str] = Counter()
    for entry in entries:
        for event in entry.inferred_events:
            action = event.get("baseline_action")
            if action == "open":
                event_count += 1
                open_event_count += 1
                if active is not True:
                    active = True
                    start = max(0.0, entry.offset_seconds)
                    opening_event = {
                        "event_type": event.get("event_type"),
                        "message": entry.message,
                        "offset_seconds": round(entry.offset_seconds, 6),
                    }
                    state_transition_count += 1
                else:
                    duplicate_open_count += 1
            elif action == "close":
                event_count += 1
                close_event_count += 1
                close_type = str(event.get("event_type") or "UNKNOWN")
                close_event_types[close_type] += 1
                if active is None and 0 < entry.offset_seconds <= duration_seconds:
                    # A first in-recording close implies the gate was active at
                    # recording start; mark this explicitly as edge inference.
                    active = True
                    start = 0.0
                    opening_event = {
                        "event_type": "INFERRED_RECORDING_EDGE",
                        "message": "First event was a close; active state inferred at start.",
                        "offset_seconds": 0.0,
                    }
                    edge_inference_used = True
                    inferred_start_count += 1
                if active is True:
                    end = min(duration_seconds, entry.offset_seconds)
                    if start is not None and end > start:
                        intervals.append(
                            RawSegment(
                                start=start,
                                end=end,
                                metadata={
                                    "source": "kraken_journal_state_transitions",
                                    "open_event": opening_event,
                                    "close_event": {
                                        "event_type": close_type,
                                        "message": entry.message,
                                        "offset_seconds": round(
                                            entry.offset_seconds, 6
                                        ),
                                    },
                                },
                            )
                        )
                    active = False
                    start = None
                    opening_event = None
                    state_transition_count += 1
                else:
                    duplicate_close_count += 1
    if active is True and start is not None and duration_seconds > start:
        intervals.append(
            RawSegment(
                start=start,
                end=duration_seconds,
                metadata={
                    "source": "kraken_journal_state_transitions",
                    "open_event": opening_event,
                    "open_ended": True,
                },
            )
        )
    return intervals, {
        "available": event_count > 0 and bool(intervals),
        "baseline_kind": "kraken_transmission_state",
        "event_count": event_count,
        "state_transition_count": state_transition_count,
        "open_event_count": open_event_count,
        "close_event_count": close_event_count,
        "duplicate_open_count": duplicate_open_count,
        "duplicate_close_count": duplicate_close_count,
        "inferred_start_count": inferred_start_count,
        "close_event_types": dict(close_event_types),
        # Kept for readers of the v1 schema.
        "transition_count": event_count,
        "interval_count": len(intervals),
        "edge_inference_used": edge_inference_used,
        "note": (
            "Transmission intervals are inferred from configurable Kraken journal patterns; they are not ground truth."
            if event_count
            else "No configured transmission open/close events were found."
        ),
    }


def build_threshold_baseline(
    entries: list[JournalEntry], duration_seconds: float
) -> tuple[list[RawSegment], dict[str, Any]]:
    """Compatibility alias for v1 callers."""
    return build_transmission_baseline(entries, duration_seconds)
