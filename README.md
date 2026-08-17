# KrakenRelay VAD Workbench

This program compares speech/activity detectors on long MP3 files, aligns their 
results with KrakenRelay logs, generates preliminary labels, and cuts short 
review clips. It can also incorporate OpenAI Whisper transcription, giving the 
system multiple independent signals to compare when building training data for a 
future custom model.

Automatic labels are preliminary and intended for building training data, not as 
ground truth.

## Run this first:

These commands are for macOS. If you're using another operating system, swap in 
the appropriate package manager and equivalent commands.

1. Install Python, ffmpeg, and Git.

   ```bash
   brew install python@3.11 ffmpeg git
   ```

2. Extract the archive, enter the project directory, and create the Python 
environments.

Core, Silero, and WebRTC environments are installed automatically. Optional 
workers can be added with INSTALL_* variables:
    
tar -xzf KrakenRelayVAD-3.0.0.tar.gz
cd KrakenRelayVAD-3.0.0

    ```bash
    PYTHON_BIN=python3.11 \
    INSTALL_TEN=1 \
    INSTALL_RNNOISE=1 \
    ./scripts/bootstrap_envs.sh
    ```
    
    
3. Configure the worker interpreters and activate the core environment.

The bootstrap script prints the appropriate export commands for the environments 
it created. Run those commands, then activate the core environment:

   ```bash
    export KRAKEN_VAD_SILERO_PYTHON="$PWD/.venv-silero/bin/python"
    export KRAKEN_VAD_WEBRTC_PYTHON="$PWD/.venv-webrtc/bin/python"
    export KRAKEN_VAD_TEN_PYTHON="$PWD/.venv-ten/bin/python"
    export KRAKEN_VAD_RNNOISE_PYTHON="$PWD/.venv-rnnoise/bin/python"

    source .venv-core/bin/activate
   ```

4. Open the TUI and configure your paths.

    ```bash
    python -m kraken_vad tui
    ```
Set the recording folder, output folder, and KrakenRelay log file. Settings are 
saved to kraken-vad.yaml and reused by the CLI.


## Features
- Compare multiple VADs, including Silero, WebRTC, TEN VAD, RNNoise, Pyannote, 
and NeMo.
- Align detector results with KrakenRelay logs.
- Generate preliminary labels and short clips for review.
- Optionally use Whisper transcription as another signal when comparing results.
- Configure runs through a TUI or YAML file.
- Run individual recordings or process directories unattended.
- Keep detector environments isolated to avoid dependency conflicts.
- Browse and inspect previous analysis runs from the TUI.
