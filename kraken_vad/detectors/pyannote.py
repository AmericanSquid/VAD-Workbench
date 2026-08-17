from __future__ import annotations

import os
from inspect import signature
from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector


class PyannoteDetector(BaseDetector):
    name = "pyannote"
    required_sample_rate = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            import torch
            from huggingface_hub import get_token
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError(
                "pyannote.audio dependencies are missing. Install this project with the "
                "'pyannote' extra inside the pyannote worker environment."
            ) from exc
        self.torch = torch
        model_id = str(self.config.get("model", "pyannote/voice-activity-detection"))
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or get_token()
        if not token:
            raise RuntimeError(
                "Pyannote needs Hugging Face authentication. Accept access for "
                "pyannote/voice-activity-detection and pyannote/segmentation, then run "
                "'.venv-pyannote/bin/hf auth login' or set HF_TOKEN."
            )
        parameters = signature(Pipeline.from_pretrained).parameters
        try:
            if "token" in parameters:
                self.pipeline = Pipeline.from_pretrained(model_id, token=token)
            else:
                self.pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)
        except Exception as exc:
            raise RuntimeError(
                f"Pyannote could not load {model_id!r}. Confirm Hugging Face access for "
                "both the VAD and segmentation repositories, then run "
                "'python -m kraken_vad doctor --detectors pyannote --load-models'. "
                f"Upstream error: {type(exc).__name__}: {exc}"
            ) from exc
        if self.pipeline is None:
            raise RuntimeError(
                f"pyannote could not load {model_id!r}. Accept its Hugging Face conditions "
                "(and the linked segmentation model conditions), then use `hf auth login` or "
                "set HF_TOKEN."
            )
        requested_device = str(self.config.get("device", "auto"))
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested_device)
        if hasattr(self.pipeline, "to"):
            self.pipeline.to(self.device)

        tunable = {
            key: self.config[key]
            for key in ("onset", "offset", "min_duration_on", "min_duration_off")
            if key in self.config
        }
        if tunable and hasattr(self.pipeline, "instantiate"):
            self.pipeline.instantiate(tunable)

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        waveform = self.torch.from_numpy(np.ascontiguousarray(samples)).unsqueeze(0)
        with self.torch.inference_mode():
            output = self.pipeline({"waveform": waveform, "sample_rate": sample_rate})
        timeline = self._extract_timeline(output)
        result: list[RawSegment] = []
        for speech in timeline:
            result.append(
                RawSegment(
                    start=chunk_start_seconds + float(speech.start),
                    end=chunk_start_seconds + float(speech.end),
                    confidence=None,
                    metadata={
                        "model": self.config.get(
                            "model", "pyannote/voice-activity-detection"
                        ),
                        "device": str(self.device),
                        "confidence_kind": None,
                    },
                )
            )
        return result

    @staticmethod
    def _extract_timeline(output: Any) -> Any:
        if hasattr(output, "get_timeline"):
            return output.get_timeline().support()
        if hasattr(output, "speaker_diarization"):
            diarization = output.speaker_diarization
            if hasattr(diarization, "get_timeline"):
                return diarization.get_timeline().support()
        if hasattr(output, "support"):
            return output.support()
        raise RuntimeError(
            f"Unsupported pyannote VAD output type: {type(output).__name__}. "
            "Use the classic pyannote/voice-activity-detection pipeline."
        )
