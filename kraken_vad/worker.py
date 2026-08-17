from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path

from .detectors import create_detector
from .detectors.base import run_detector_on_pcm

EMIT_LOCK = threading.Lock()


def emit(payload: dict) -> None:
    with EMIT_LOCK:
        print(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True
        )


def heartbeat(stop: threading.Event, detector: str) -> None:
    started = time.monotonic()
    while not stop.wait(2.0):
        elapsed = time.monotonic() - started
        emit(
            {
                "type": "heartbeat",
                "detector": detector,
                "elapsed_seconds": elapsed,
                "message": f"worker active ({elapsed:.0f}s elapsed)",
            }
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal Kraken VAD detector worker")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--pcm", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--total-samples", type=int, required=True)
    parser.add_argument("--chunk-seconds", type=float, required=True)
    parser.add_argument("--chunk-overlap-seconds", type=float, required=True)
    parser.add_argument("--merge-gap-seconds", type=float, default=0.08)
    parser.add_argument("--config-json", default="{}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    heartbeat_stop = threading.Event()
    heartbeat_thread = threading.Thread(
        target=heartbeat,
        args=(heartbeat_stop, args.detector),
        name=f"{args.detector}-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        config = json.loads(args.config_json)
        if not isinstance(config, dict):
            raise TypeError("--config-json must decode to an object")
        emit({"type": "status", "detector": args.detector, "message": "loading model"})
        detector = create_detector(args.detector, config)
        emit({"type": "ready", "detector": args.detector})
        segments, runtime = run_detector_on_pcm(
            detector=detector,
            pcm_path=args.pcm,
            sample_rate=args.sample_rate,
            total_samples=args.total_samples,
            chunk_seconds=args.chunk_seconds,
            overlap_seconds=args.chunk_overlap_seconds,
            merge_gap_seconds=args.merge_gap_seconds,
            progress=emit,
        )
        emit(
            {
                "type": "result",
                "detector": args.detector,
                "runtime_seconds": runtime,
                "segments": [segment.to_dict() for segment in segments],
            }
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - process boundary reports adapter failures as JSON
        emit(
            {
                "type": "error",
                "detector": args.detector,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
