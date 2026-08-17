from __future__ import annotations

from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector


class SileroDetector(BaseDetector):
    name = "silero"
    required_sample_rate = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "Silero dependencies are missing. Install this project with the 'silero' extra "
                "inside the Silero worker environment."
            ) from exc
        self.torch = torch
        self.get_speech_timestamps = get_speech_timestamps
        self.model = load_silero_vad(onnx=bool(self.config.get("onnx", True)))

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        tensor = self.torch.from_numpy(np.ascontiguousarray(samples))
        parameters = {
            "sampling_rate": sample_rate,
            "threshold": float(self.config.get("threshold", 0.5)),
            "min_speech_duration_ms": int(
                self.config.get("min_speech_duration_ms", 100)
            ),
            "min_silence_duration_ms": int(
                self.config.get("min_silence_duration_ms", 150)
            ),
            "speech_pad_ms": int(self.config.get("speech_pad_ms", 30)),
        }
        if "max_speech_duration_s" in self.config:
            parameters["max_speech_duration_s"] = float(
                self.config["max_speech_duration_s"]
            )
        timestamps = self.get_speech_timestamps(tensor, self.model, **parameters)

        frame_probabilities: list[tuple[float, float]] = []
        if self.config.get("emit_confidence", True):
            frame_probabilities = self._calculate_probabilities(samples, sample_rate)

        result: list[RawSegment] = []
        for item in timestamps:
            local_start = float(item["start"]) / sample_rate
            local_end = float(item["end"]) / sample_rate
            scores = [
                probability
                for midpoint, probability in frame_probabilities
                if local_start <= midpoint < local_end
            ]
            result.append(
                RawSegment(
                    start=chunk_start_seconds + local_start,
                    end=chunk_start_seconds + local_end,
                    confidence=float(np.mean(scores)) if scores else None,
                    metadata={
                        "threshold": parameters["threshold"],
                        "confidence_kind": "mean_frame_speech_probability"
                        if scores
                        else None,
                    },
                )
            )
        return result

    def _calculate_probabilities(
        self, samples: np.ndarray, sample_rate: int
    ) -> list[tuple[float, float]]:
        window = 512 if sample_rate == 16_000 else 256
        probabilities: list[tuple[float, float]] = []
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()
        with self.torch.no_grad():
            for start in range(0, len(samples), window):
                frame = samples[start : start + window]
                if len(frame) < window:
                    frame = np.pad(frame, (0, window - len(frame)))
                score = self.model(
                    self.torch.from_numpy(np.ascontiguousarray(frame)), sample_rate
                )
                probabilities.append(
                    ((start + window / 2) / sample_rate, float(score.item()))
                )
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()
        return probabilities
