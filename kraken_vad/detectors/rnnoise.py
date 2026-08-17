from __future__ import annotations

from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector, probabilities_to_segments


class RnNoiseDetector(BaseDetector):
    """Expose RNNoise's native 10 ms speech probability as a VAD."""

    name = "rnnoise"
    required_sample_rate = 48_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            from pyrnnoise import RNNoise
        except ImportError as exc:
            raise RuntimeError(
                "RNNoise dependencies are missing. Install the 'rnnoise' worker environment."
            ) from exc
        self.denoiser = RNNoise(sample_rate=self.required_sample_rate)

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        pcm = np.clip(samples * 32768.0, -32768, 32767).astype(np.int16)
        probabilities: list[float] = []
        # partial=True flushes and resets RNNoise at each bounded outer chunk,
        # avoiding recurrent-state contamination from chunk overlap.
        for probability, _denoised in self.denoiser.denoise_chunk(
            pcm[np.newaxis, :], partial=True
        ):
            flattened = np.asarray(probability).reshape(-1)
            if flattened.size:
                probabilities.append(float(flattened[0]))

        frame_seconds = 0.01  # RNNoise uses 480 samples at 48 kHz.
        onset = float(self.config.get("onset", 0.5))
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
                "frame_seconds": frame_seconds,
                "onset": onset,
                "offset": float(self.config.get("offset", 0.4)),
                "confidence_kind": "mean_frame_speech_probability",
            },
        )
