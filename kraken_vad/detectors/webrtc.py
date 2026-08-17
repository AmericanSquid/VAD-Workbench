from __future__ import annotations

from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector, probabilities_to_segments


class WebRtcDetector(BaseDetector):
    name = "webrtc"
    required_sample_rate = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            import webrtcvad
        except ImportError as exc:
            raise RuntimeError(
                "WebRTC VAD dependencies are missing. Install this project with the 'webrtc' "
                "extra inside the WebRTC worker environment."
            ) from exc
        self.frame_ms = int(self.config.get("frame_ms", 20))
        if self.frame_ms not in {10, 20, 30}:
            raise ValueError("WebRTC frame_ms must be 10, 20, or 30")
        self.aggressiveness = int(self.config.get("aggressiveness", 2))
        if self.aggressiveness not in {0, 1, 2, 3}:
            raise ValueError("WebRTC aggressiveness must be 0, 1, 2, or 3")
        self.vad = webrtcvad.Vad(self.aggressiveness)

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        frame_samples = sample_rate * self.frame_ms // 1000
        pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2")
        decisions: list[float] = []
        for start in range(0, len(pcm), frame_samples):
            frame = pcm[start : start + frame_samples]
            if len(frame) < frame_samples:
                frame = np.pad(frame, (0, frame_samples - len(frame)))
            decisions.append(
                1.0 if self.vad.is_speech(frame.tobytes(), sample_rate) else 0.0
            )
        segments = probabilities_to_segments(
            decisions,
            frame_seconds=self.frame_ms / 1000.0,
            chunk_start_seconds=chunk_start_seconds,
            onset=0.5,
            offset=0.5,
            min_duration_on=float(self.config.get("min_speech_duration_ms", 100))
            / 1000.0,
            min_duration_off=float(self.config.get("min_silence_duration_ms", 200))
            / 1000.0,
            pad_onset=float(self.config.get("speech_pad_ms", 30)) / 1000.0,
            pad_offset=float(self.config.get("speech_pad_ms", 30)) / 1000.0,
            metadata={
                "aggressiveness": self.aggressiveness,
                "frame_ms": self.frame_ms,
                "confidence_kind": None,
            },
        )
        # The WebRTC API is binary. A mean of 0/1 frames is not a model confidence.
        for segment in segments:
            segment.confidence = None
        return segments
