from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .detectors import DETECTOR_NAMES
from .runner import AnalysisOptions, resolve_detector_python

COMPONENT_MODULES = {
    "silero": "silero_vad",
    "webrtc": "webrtcvad",
    "pyannote": "pyannote.audio",
    "nemo": "nemo",
    "ten": "ten_vad",
    "rnnoise": "pyrnnoise",
    "whisper": "whisper",
}


def check_components(
    options: AnalysisOptions,
    names: list[str],
    load_models: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    project_root = Path(__file__).resolve().parent.parent
    for name in names:
        configured = options.detector_python
        if name == "whisper":
            configured = (
                {"whisper": options.transcription_python}
                if options.transcription_python
                else {}
            )
        try:
            executable = resolve_detector_python(name, configured)
        except Exception as exc:  # noqa: BLE001 - diagnostic records every failure
            results.append({"component": name, "status": "ERROR", "message": str(exc)})
            continue

        module_name = COMPONENT_MODULES[name]
        config = (
            options.transcription_config
            if name == "whisper"
            else options.detector_configs[name]
        )
        script = _diagnostic_script(name, module_name, config, load_models)
        environment = dict(os.environ)
        if name == "pyannote" and bool(
            config.get("allow_legacy_checkpoint_loading", True)
        ):
            environment.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        completed = subprocess.run(
            [executable, "-c", script],
            cwd=project_root,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        message = (completed.stdout or completed.stderr).strip()
        results.append(
            {
                "component": name,
                "status": "OK" if completed.returncode == 0 else "ERROR",
                "python": executable,
                "message": message or f"process exited {completed.returncode}",
            }
        )
    return results


def valid_component_names() -> tuple[str, ...]:
    return (*DETECTOR_NAMES, "whisper")


def _diagnostic_script(
    name: str,
    module_name: str,
    config: dict[str, Any],
    load_models: bool,
) -> str:
    config_json = json.dumps(config, separators=(",", ":"))
    lines = [
        "import importlib, json",
        f"importlib.import_module({module_name!r})",
    ]
    if name == "pyannote":
        auth_message = (
            "Hugging Face login is missing. Accept access for "
            "pyannote/voice-activity-detection and pyannote/segmentation, then "
            "run .venv-pyannote/bin/hf auth login"
        )
        lines.extend(
            [
                "from huggingface_hub import get_token",
                f"assert get_token(), {auth_message!r}",
            ]
        )
    if load_models:
        if name == "whisper":
            lines.extend(
                [
                    "import torch, whisper",
                    f"cfg=json.loads({config_json!r})",
                    "device=str(cfg.get('device','auto'))",
                    "device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device",
                    "whisper.load_model(str(cfg.get('model','turbo')), device=device)",
                ]
            )
        else:
            lines.extend(
                [
                    "from kraken_vad.detectors import create_detector",
                    f"cfg=json.loads({config_json!r})",
                    f"detector=create_detector({name!r}, cfg)",
                    "detector.close()",
                ]
            )
    lines.append(
        f"print({('dependency, authentication, and model load OK' if load_models else 'dependency and authentication check OK')!r})"
    )
    return "\n".join(lines)
