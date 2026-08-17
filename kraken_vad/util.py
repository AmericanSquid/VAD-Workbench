from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class KrakenVadError(RuntimeError):
    """Expected, user-actionable runner error."""


def require_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise KrakenVadError(
            f"Unknown timezone {name!r}. Install tzdata or choose an IANA name such as "
            "America/New_York."
        ) from exc


def parse_recording_start(
    path: Path,
    time_format: str,
    timezone_name: str,
    filename_time_regex: str | None = None,
    dst_fold: int = 0,
) -> datetime:
    """Parse a wall-clock timestamp from a filename using an explicit contract.

    Without a regex, the complete filename stem is parsed. With a regex, the
    named group ``timestamp`` (or the first capture group) is parsed.
    """
    source = path.stem
    if filename_time_regex:
        try:
            match = re.search(filename_time_regex, source)
        except re.error as exc:
            raise KrakenVadError(f"Invalid --filename-time-regex: {exc}") from exc
        if not match:
            raise KrakenVadError(
                f"Filename {path.name!r} did not match --filename-time-regex "
                f"{filename_time_regex!r}."
            )
        if "timestamp" in match.groupdict():
            source = match.group("timestamp")
        elif match.groups():
            source = match.group(1)
        else:
            source = match.group(0)

    try:
        # Awareness is attached immediately below when the format contains no %z.
        parsed = datetime.strptime(source, time_format)  # noqa: DTZ007
    except ValueError as exc:
        hint = (
            f"Could not parse timestamp {source!r} from {path.name!r} with format "
            f"{time_format!r}."
        )
        if not filename_time_regex:
            hint += " If the stem contains extra text, also pass --filename-time-regex."
        raise KrakenVadError(hint) from exc

    target_tz = require_timezone(timezone_name)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=target_tz, fold=dst_fold)
    return parsed.astimezone(target_tz)


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise KrakenVadError(f"Could not read JSON file {path}: {exc}") from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
    os.replace(temporary, path)
    return count


def safe_output_name(path: Path) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._")
    return value or "recording"


def parse_name_value(items: list[str] | None, option_name: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise KrakenVadError(f"{option_name} expects NAME=VALUE; got {item!r}.")
        name, value = item.split("=", 1)
        name = name.strip().lower()
        value = value.strip()
        if not name or not value:
            raise KrakenVadError(f"{option_name} expects non-empty NAME=VALUE.")
        parsed[name] = value
    return parsed


def json_safe(value: Any) -> Any:
    """Make journal fields serializable without discarding binary values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"encoding": "hex", "data": value.hex()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    return str(value)
