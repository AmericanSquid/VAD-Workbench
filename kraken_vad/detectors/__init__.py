from __future__ import annotations

from typing import Any

from .base import BaseDetector

DETECTOR_NAMES = ("silero", "webrtc", "pyannote", "nemo", "ten", "rnnoise")

DETECTOR_SAMPLE_RATES = {
    "silero": 16_000,
    "webrtc": 16_000,
    "pyannote": 16_000,
    "nemo": 16_000,
    "ten": 16_000,
    "rnnoise": 48_000,
}


def create_detector(name: str, config: dict[str, Any]) -> BaseDetector:
    normalized = name.lower()
    if normalized == "silero":
        from .silero import SileroDetector

        return SileroDetector(config)
    if normalized == "webrtc":
        from .webrtc import WebRtcDetector

        return WebRtcDetector(config)
    if normalized == "pyannote":
        from .pyannote import PyannoteDetector

        return PyannoteDetector(config)
    if normalized == "nemo":
        from .nemo import NemoDetector

        return NemoDetector(config)
    if normalized == "ten":
        from .ten import TenDetector

        return TenDetector(config)
    if normalized == "rnnoise":
        from .rnnoise import RnNoiseDetector

        return RnNoiseDetector(config)
    raise ValueError(
        f"Unknown detector {name!r}; choose from {', '.join(DETECTOR_NAMES)}"
    )


def detector_sample_rate(name: str) -> int:
    try:
        return DETECTOR_SAMPLE_RATES[name.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown detector {name!r}; choose from {', '.join(DETECTOR_NAMES)}"
        ) from exc
