from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .models import SCHEMA_VERSION

EMIT_LOCK = threading.Lock()


def emit(payload: dict[str, Any]) -> None:
    with EMIT_LOCK:
        print(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True
        )


def heartbeat(stop: threading.Event) -> None:
    started = time.monotonic()
    while not stop.wait(2.0):
        emit({"type": "heartbeat", "elapsed_seconds": time.monotonic() - started})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal bounded Whisper worker")
    parser.add_argument("--pcm", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--total-samples", type=int, required=True)
    parser.add_argument("--regions-json", type=Path, required=True)
    parser.add_argument("--config-json", default="{}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        if args.sample_rate != 16_000:
            raise ValueError(f"Whisper requires 16 kHz PCM; got {args.sample_rate} Hz")
        config = json.loads(args.config_json)
        regions = json.loads(args.regions_json.read_text(encoding="utf-8"))
        import torch
        import whisper

        requested_device = str(config.get("device", "auto"))
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = str(config.get("model", "turbo"))
        emit(
            {"type": "status", "message": f"loading {model_name} on {requested_device}"}
        )
        load_options: dict[str, Any] = {"device": requested_device}
        if config.get("download_root"):
            load_options["download_root"] = str(config["download_root"])
        model = whisper.load_model(model_name, **load_options)
        emit({"type": "status", "message": "model ready"})

        available_samples = args.pcm.stat().st_size // 2
        total_samples = min(args.total_samples, available_samples)
        pcm = np.memmap(args.pcm, dtype="<i2", mode="r", shape=(available_samples,))
        segments: list[dict[str, Any]] = []
        languages: set[str] = set()
        try:
            for region_index, region in enumerate(regions, start=1):
                region_start = max(0.0, float(region["start_offset_seconds"]))
                region_end = min(
                    total_samples / args.sample_rate,
                    float(region["end_offset_seconds"]),
                )
                start_sample = round(region_start * args.sample_rate)
                end_sample = round(region_end * args.sample_rate)
                samples = (
                    np.asarray(pcm[start_sample:end_sample], dtype=np.float32) / 32768.0
                )
                options: dict[str, Any] = {
                    "task": "transcribe",
                    "verbose": False,
                    "word_timestamps": bool(config.get("word_timestamps", True)),
                    "condition_on_previous_text": bool(
                        config.get("condition_on_previous_text", False)
                    ),
                    "fp16": bool(config.get("fp16", requested_device == "cuda")),
                }
                language = config.get("language")
                if language:
                    options["language"] = str(language)
                if config.get("initial_prompt"):
                    options["initial_prompt"] = str(config["initial_prompt"])
                result = model.transcribe(samples, **options)
                if result.get("language"):
                    languages.add(str(result["language"]))
                for item in result.get("segments", []):
                    normalized = normalize_segment(
                        item, region_start, region_end, config
                    )
                    if normalized is not None:
                        segments.append(normalized)
                emit(
                    {
                        "type": "progress",
                        "region_index": region_index,
                        "region_count": len(regions),
                    }
                )
        finally:
            del pcm

        segments.sort(
            key=lambda item: (item["start_offset_seconds"], item["end_offset_seconds"])
        )
        evidence_count = sum(bool(item["word_evidence"]) for item in segments)
        emit(
            {
                "type": "result",
                "result": {
                    "schema_version": SCHEMA_VERSION,
                    "engine": "openai_whisper",
                    "status": "ok",
                    "runtime_seconds": round(time.monotonic() - started, 3),
                    "model": model_name,
                    "device": requested_device,
                    "configured_language": config.get("language"),
                    "detected_languages": sorted(languages),
                    "checked_regions": regions,
                    "segments": segments,
                    "segment_count": len(segments),
                    "evidence_segment_count": evidence_count,
                    "text": " ".join(
                        item["text"] for item in segments if item["word_evidence"]
                    ).strip(),
                    "disclaimer": (
                        "Whisper text is supporting evidence, not a VAD vote or ground truth. "
                        "FM hiss, tones, and silence can produce hallucinated text."
                    ),
                },
            }
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - process boundary returns actionable errors
        emit({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        stop.set()
        thread.join(timeout=1.0)


def normalize_segment(
    item: dict[str, Any],
    region_start: float,
    region_end: float,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    text = str(item.get("text", "")).strip()
    start = max(region_start, region_start + float(item.get("start", 0.0)))
    end = min(region_end, region_start + float(item.get("end", 0.0)))
    if end <= start:
        return None
    no_speech = _optional_float(item.get("no_speech_prob"))
    average_logprob = _optional_float(item.get("avg_logprob"))
    minimum_characters = int(config.get("minimum_text_characters", 2))
    word_evidence = (
        len(text) >= minimum_characters
        and (
            no_speech is None
            or no_speech <= float(config.get("no_speech_probability_max", 0.6))
        )
        and (
            average_logprob is None
            or average_logprob >= float(config.get("avg_logprob_min", -1.0))
        )
    )
    words = []
    for word in item.get("words") or []:
        word_start = max(start, region_start + float(word.get("start", 0.0)))
        word_end = min(end, region_start + float(word.get("end", 0.0)))
        words.append(
            {
                "word": str(word.get("word", "")),
                "start_offset_seconds": round(word_start, 6),
                "end_offset_seconds": round(word_end, 6),
                "probability": _optional_float(word.get("probability")),
            }
        )
    return {
        "start_offset_seconds": round(start, 6),
        "end_offset_seconds": round(end, 6),
        "duration_seconds": round(end - start, 6),
        "text": text,
        "word_evidence": word_evidence,
        "validation": "WORD_EVIDENCE" if word_evidence else "LOW_CONFIDENCE_TEXT",
        "avg_logprob": average_logprob,
        "no_speech_probability": no_speech,
        "compression_ratio": _optional_float(item.get("compression_ratio")),
        "temperature": _optional_float(item.get("temperature")),
        "words": words,
    }


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else round(float(value), 6)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
