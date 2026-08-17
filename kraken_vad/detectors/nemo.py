from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..models import RawSegment
from .base import BaseDetector, probabilities_to_segments


class NemoDetector(BaseDetector):
    name = "nemo"
    required_sample_rate = 16_000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        try:
            import torch
            from nemo.collections.asr.models import EncDecFrameClassificationModel
        except ImportError as exc:
            raise RuntimeError(
                "NVIDIA NeMo ASR dependencies are missing. Install this project with the "
                "'nemo' extra inside the NeMo worker environment."
            ) from exc
        self.torch = torch
        requested_device = str(self.config.get("device", "auto"))
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested_device)
        model_name = str(self.config.get("model", "vad_multilingual_frame_marblenet"))
        if Path(model_name).suffix == ".nemo" or Path(model_name).is_file():
            self.model = EncDecFrameClassificationModel.restore_from(model_name)
        else:
            self.model = EncDecFrameClassificationModel.from_pretrained(
                model_name=model_name
            )
        self.model.eval()
        self.model.to(self.device)
        labels = list(getattr(self.model.cfg, "labels", []))
        self.speech_index = self._speech_label_index(labels)
        self.labels = [str(label) for label in labels]

    def detect_chunk(
        self, samples: np.ndarray, sample_rate: int, chunk_start_seconds: float
    ) -> list[RawSegment]:
        signal = (
            self.torch.from_numpy(np.ascontiguousarray(samples))
            .unsqueeze(0)
            .to(self.device)
        )
        length = self.torch.tensor(
            [len(samples)], dtype=self.torch.long, device=self.device
        )
        with self.torch.inference_mode():
            output = self.model.forward(input_signal=signal, input_signal_length=length)
        logits = self._extract_logits(output)
        if logits.ndim == 3:
            logits = logits[0]
        probabilities = self.torch.softmax(logits, dim=-1)[:, self.speech_index]
        values = probabilities.detach().float().cpu().numpy().tolist()
        frame_seconds = float(self.config.get("frame_seconds", 0.02))
        maximum_frames = math.ceil(len(samples) / sample_rate / frame_seconds) + 1
        values = values[:maximum_frames]
        return probabilities_to_segments(
            values,
            frame_seconds=frame_seconds,
            chunk_start_seconds=chunk_start_seconds,
            onset=float(self.config.get("onset", 0.3)),
            offset=float(self.config.get("offset", 0.3)),
            min_duration_on=float(self.config.get("min_duration_on", 0.2)),
            min_duration_off=float(self.config.get("min_duration_off", 0.2)),
            pad_onset=float(self.config.get("pad_onset", 0.2)),
            pad_offset=float(self.config.get("pad_offset", 0.2)),
            metadata={
                "model": self.config.get("model", "vad_multilingual_frame_marblenet"),
                "device": str(self.device),
                "frame_seconds": frame_seconds,
                "onset": float(self.config.get("onset", 0.3)),
                "offset": float(self.config.get("offset", 0.3)),
                "speech_label_index": self.speech_index,
                "labels": self.labels,
                "confidence_kind": "mean_frame_speech_probability",
            },
        )

    @staticmethod
    def _extract_logits(output: Any) -> Any:
        if isinstance(output, tuple):
            return output[0]
        if isinstance(output, dict):
            for key in ("logits", "predictions", "output"):
                if key in output:
                    return output[key]
        return output

    @staticmethod
    def _speech_label_index(labels: list[Any]) -> int:
        normalized = [str(label).lower().replace("_", "-") for label in labels]
        for index, label in enumerate(normalized):
            if label == "speech":
                return index
        for index, label in enumerate(normalized):
            if "speech" in label and not any(
                prefix in label for prefix in ("non", "no-", "background")
            ):
                return index
        return 1 if len(labels) > 1 else 0
