from __future__ import annotations

from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector, probabilities_to_segments


class TenDetector(BaseDetector):
    """TEN VAD's 16 ms streaming probability output."""

    name = "ten"
    required_sample_rate = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            from ten_vad import TenVad
        except ImportError as exc:
            raise RuntimeError(
                "TEN VAD dependencies are missing. Install the 'ten' worker environment."
            ) from exc
        self.TenVad = TenVad
        self.hop_size = int(self.config.get("hop_size", 256))
        if self.hop_size not in {160, 256}:
            raise ValueError("TEN VAD hop_size must be 160 or 256 samples")

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        onset = float(self.config.get("onset", 0.5))
        pcm = np.clip(samples * 32768.0, -32768, 32767).astype(np.int16)
        probabilities: list[float] = []

        # TEN has recurrent state. A fresh tiny state per outer chunk prevents
        # overlap audio from being fed into the same state twice.
        vad = self.TenVad(self.hop_size, onset)
        try:
            for start in range(0, len(pcm), self.hop_size):
                frame = pcm[start : start + self.hop_size]
                if len(frame) < self.hop_size:
                    frame = np.pad(frame, (0, self.hop_size - len(frame))).astype(
                        np.int16, copy=False
                    )
                probability, _flag = vad.process(np.ascontiguousarray(frame))
                probabilities.append(float(probability))
        finally:
            # CPython releases the native TEN handle immediately here.
            del vad

        frame_seconds = self.hop_size / sample_rate
        return probabilities_to_segments(
            probabilities,
            frame_seconds=frame_seconds,
            chunk_start_seconds=chunk_start_seconds,
            onset=onset,
            offset=float(self.config.get("offset", 0.4)),
            min_duration_on=float(self.config.get("min_duration_on", 0.1)),
            min_duration_off=float(self.config.get("min_duration_off", 0.2)),
            pad_onset=float(self.config.get("pad_onset", 0.03)),
            pad_offset=float(self.config.get("pad_offset", 0.05)),
            metadata={
                "hop_size": self.hop_size,
                "frame_seconds": frame_seconds,
                "onset": onset,
                "offset": float(self.config.get("offset", 0.4)),
                "confidence_kind": "mean_frame_speech_probability",
            },
        )
