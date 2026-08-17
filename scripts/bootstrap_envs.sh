#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3.11}"

create_worker_env() {
  worker_name="$1"
  package_extra="$2"
  environment_path="$project_root/.venv-$worker_name"
  "$python_bin" -m venv "$environment_path"
  "$environment_path/bin/python" -m pip install --upgrade pip wheel setuptools
  "$environment_path/bin/python" -m pip install -e "$project_root[$package_extra]"
}

create_worker_env core test
create_worker_env silero silero
create_worker_env webrtc webrtc

case "${INSTALL_TEN:-0}" in
  1|true|TRUE|yes|YES) create_worker_env ten ten ;;
esac

case "${INSTALL_RNNOISE:-0}" in
  1|true|TRUE|yes|YES) create_worker_env rnnoise rnnoise ;;
esac

case "${INSTALL_NEMO:-0}" in
  1|true|TRUE|yes|YES) create_worker_env nemo nemo ;;
esac

case "${INSTALL_PYANNOTE:-0}" in
  1|true|TRUE|yes|YES)
    create_worker_env pyannote pyannote
    ;;
esac

case "${INSTALL_WHISPER:-0}" in
  1|true|TRUE|yes|YES) create_worker_env whisper whisper ;;
esac

if [[ ! -f "$project_root/kraken-vad.yaml" ]]; then
  cp "$project_root/configs/kraken-vad.example.yaml" "$project_root/kraken-vad.yaml"
fi

echo
echo "Environments created. Configure workers with:"
echo "export KRAKEN_VAD_SILERO_PYTHON='$project_root/.venv-silero/bin/python'"
echo "export KRAKEN_VAD_WEBRTC_PYTHON='$project_root/.venv-webrtc/bin/python'"
for worker_name in ten rnnoise nemo whisper; do
  variable_name="KRAKEN_VAD_$(printf '%s' "$worker_name" | tr '[:lower:]' '[:upper:]')_PYTHON"
  if [[ -x "$project_root/.venv-$worker_name/bin/python" ]]; then
    echo "export $variable_name='$project_root/.venv-$worker_name/bin/python'"
  fi
done
if [[ -x "$project_root/.venv-pyannote/bin/python" ]]; then
  echo "export KRAKEN_VAD_PYANNOTE_PYTHON='$project_root/.venv-pyannote/bin/python'"
  echo "# Then accept both gated Pyannote models and run:"
  echo "# $project_root/.venv-pyannote/bin/hf auth login"
else
  echo "# Optional pyannote was skipped. Re-run with INSTALL_PYANNOTE=1 to add it."
fi
echo "source '$project_root/.venv-core/bin/activate'"
echo
echo "Persistent settings file: $project_root/kraken-vad.yaml"
echo "After activation, check selected workers with: python -m kraken_vad doctor"
