from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .models import AudioInfo, PcmCacheInfo, RawSegment
from .util import KrakenVadError, write_json

CANONICAL_SAMPLE_RATE = 16_000


def require_program(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise KrakenVadError(
            f"Required program {name!r} was not found on PATH. Install ffmpeg "
            "(which also supplies ffprobe)."
        )
    return resolved


def probe_audio(path: Path) -> AudioInfo:
    ffprobe = require_program("ffprobe")
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration,format_name,bit_rate:stream=codec_type,sample_rate,channels",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise KrakenVadError(
            f"ffprobe could not inspect {path}: {completed.stderr.strip() or 'unknown error'}"
        )
    try:
        payload = json.loads(completed.stdout)
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise KrakenVadError(
            f"ffprobe returned no usable duration for {path}."
        ) from exc

    audio_stream = next(
        (
            stream
            for stream in payload.get("streams", [])
            if stream.get("codec_type") == "audio"
        ),
        {},
    )
    return AudioInfo(
        path=path.resolve(),
        duration_seconds=duration,
        format_name=payload.get("format", {}).get("format_name"),
        bit_rate=_optional_int(payload.get("format", {}).get("bit_rate")),
        source_sample_rate=_optional_int(audio_stream.get("sample_rate")),
        channels=_optional_int(audio_stream.get("channels")),
    )


def _optional_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def audio_fingerprint(path: Path, sample_rate: int) -> str:
    stat = path.stat()
    material = f"{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}\0{sample_rate}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def build_pcm_cache(
    source: Path,
    cache_root: Path,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
    progress: Callable[[float], None] | None = None,
    expected_duration: float | None = None,
) -> PcmCacheInfo:
    """Decode once to one mono 16-bit PCM cache shared by every detector.

    This is intentionally raw PCM rather than WAV: one hour at 16 kHz mono is
    about 115 MiB, memory mapping is trivial, and no detector gets a duplicate.
    """
    ffmpeg = require_program("ffmpeg")
    fingerprint = audio_fingerprint(source, sample_rate)
    cache_directory = cache_root / fingerprint
    pcm_path = cache_directory / "audio.s16le"
    metadata_path = cache_directory / "metadata.json"

    if (
        pcm_path.is_file()
        and metadata_path.is_file()
        and pcm_path.stat().st_size % 2 == 0
    ):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("fingerprint") == fingerprint
                and metadata.get("complete") is True
            ):
                total_samples = pcm_path.stat().st_size // 2
                return PcmCacheInfo(
                    path=pcm_path,
                    sample_rate=sample_rate,
                    total_samples=total_samples,
                    duration_seconds=total_samples / sample_rate,
                    cache_hit=True,
                )
        except (OSError, json.JSONDecodeError):
            pass

    cache_directory.mkdir(parents=True, exist_ok=True)
    temporary = cache_directory / "audio.s16le.partial"
    if temporary.exists():
        temporary.unlink()

    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "-progress",
        "pipe:1",
        "-y",
        str(temporary),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key in {"out_time_us", "out_time_ms"} and progress and expected_duration:
                try:
                    # ffmpeg historically labels microseconds as out_time_ms in some builds.
                    seconds = int(value) / 1_000_000
                    progress(min(1.0, seconds / expected_duration))
                except ValueError:
                    pass
        stderr = process.stderr.read() if process.stderr else ""
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        if temporary.exists():
            temporary.unlink()
        raise

    if return_code != 0:
        if temporary.exists():
            temporary.unlink()
        raise KrakenVadError(
            f"ffmpeg could not decode {source}: {stderr.strip() or 'unknown error'}"
        )
    if not temporary.exists() or temporary.stat().st_size == 0:
        raise KrakenVadError(f"ffmpeg produced no PCM audio for {source}.")
    if temporary.stat().st_size % 2:
        temporary.unlink()
        raise KrakenVadError("Decoded PCM cache has an invalid odd byte count.")

    os.replace(temporary, pcm_path)
    total_samples = pcm_path.stat().st_size // 2
    write_json(
        metadata_path,
        {
            "complete": True,
            "fingerprint": fingerprint,
            "source": str(source.resolve()),
            "source_size": source.stat().st_size,
            "source_mtime_ns": source.stat().st_mtime_ns,
            "sample_rate": sample_rate,
            "sample_format": "signed 16-bit little-endian mono",
            "total_samples": total_samples,
            "duration_seconds": total_samples / sample_rate,
        },
    )
    if progress:
        progress(1.0)
    return PcmCacheInfo(
        path=pcm_path,
        sample_rate=sample_rate,
        total_samples=total_samples,
        duration_seconds=total_samples / sample_rate,
        cache_hit=False,
    )


def detect_energy_activity(
    pcm_path: Path,
    sample_rate: int,
    total_samples: int,
    frame_seconds: float = 0.1,
) -> tuple[list[RawSegment], dict[str, object]]:
    """Build a lightweight alignment reference from robust frame energy.

    Only a small batch of the memory-mapped PCM is converted at once, so this
    remains bounded for hour-long recordings. This is an alignment aid, not a
    fifth VAD and never contributes a pseudo-label vote.
    """
    frame_samples = max(1, round(sample_rate * frame_seconds))
    frame_count = math.ceil(total_samples / frame_samples)
    if frame_count < 2:
        return [], {"available": False, "reason": "Audio was too short."}
    pcm = np.memmap(pcm_path, dtype="<i2", mode="r", shape=(total_samples,))
    dbfs = np.empty(frame_count, dtype=np.float32)
    frames_per_batch = max(1, round(60.0 / frame_seconds))
    for batch_start in range(0, frame_count, frames_per_batch):
        batch_end = min(frame_count, batch_start + frames_per_batch)
        for frame_index in range(batch_start, batch_end):
            start = frame_index * frame_samples
            end = min(total_samples, start + frame_samples)
            values = np.asarray(pcm[start:end], dtype=np.float32)
            rms = float(np.sqrt(np.mean(values * values))) if values.size else 0.0
            dbfs[frame_index] = 20.0 * math.log10(max(rms / 32768.0, 1e-7))

    spread = float(np.percentile(dbfs, 95) - np.percentile(dbfs, 5))
    if spread < 3.0:
        return [], {
            "available": False,
            "reason": "Frame energy was nearly constant.",
            "dynamic_range_db": round(spread, 3),
        }
    threshold = _otsu_threshold(dbfs)
    active = dbfs >= threshold
    active = _bridge_boolean_gaps(active, maximum_gap_frames=2)
    segments: list[RawSegment] = []
    start_index: int | None = None
    for index, value in enumerate(np.append(active, False)):
        if value and start_index is None:
            start_index = index
        elif not value and start_index is not None:
            if index - start_index >= 2:
                segments.append(
                    RawSegment(
                        start=start_index * frame_seconds,
                        end=min(total_samples / sample_rate, index * frame_seconds),
                        metadata={
                            "source": "pcm_frame_energy",
                            "threshold_dbfs": round(threshold, 3),
                        },
                    )
                )
            start_index = None
    return segments, {
        "available": bool(segments),
        "frame_seconds": frame_seconds,
        "threshold_dbfs": round(threshold, 3),
        "dynamic_range_db": round(spread, 3),
        "activity_fraction": round(float(np.mean(active)), 6),
        "segment_count": len(segments),
    }


def _otsu_threshold(values: np.ndarray) -> float:
    lower = float(np.percentile(values, 1))
    upper = float(np.percentile(values, 99))
    if upper <= lower:
        return lower
    histogram, edges = np.histogram(values, bins=128, range=(lower, upper))
    centers = (edges[:-1] + edges[1:]) / 2.0
    weights = histogram.astype(np.float64)
    total = float(np.sum(weights))
    cumulative_weight = np.cumsum(weights)
    cumulative_mean = np.cumsum(weights * centers)
    global_mean = cumulative_mean[-1]
    denominator = cumulative_weight * (total - cumulative_weight)
    variance = np.zeros_like(denominator)
    usable = denominator > 0
    variance[usable] = (
        global_mean * cumulative_weight[usable] - cumulative_mean[usable] * total
    ) ** 2 / denominator[usable]
    return float(centers[int(np.argmax(variance))])


def _bridge_boolean_gaps(values: np.ndarray, maximum_gap_frames: int) -> np.ndarray:
    bridged = values.copy()
    false_start: int | None = None
    for index, value in enumerate(np.append(values, True)):
        if not value and false_start is None:
            false_start = index
        elif value and false_start is not None:
            if (
                false_start > 0
                and index < len(values)
                and index - false_start <= maximum_gap_frames
            ):
                bridged[false_start:index] = True
            false_start = None
    return bridged


def extract_wav_clip(
    source: Path,
    destination: Path,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int = CANONICAL_SAMPLE_RATE,
) -> None:
    ffmpeg = require_program("ffmpeg")
    destination.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.001, end_seconds - start_seconds)
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-ss",
        f"{max(0.0, start_seconds):.6f}",
        "-t",
        f"{duration:.6f}",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        "-y",
        str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise KrakenVadError(
            f"ffmpeg could not create review clip {destination.name}: "
            f"{completed.stderr.strip() or 'unknown error'}"
        )
