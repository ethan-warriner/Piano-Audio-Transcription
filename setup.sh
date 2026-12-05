#!/usr/bin/env bash
set -euo pipefail

# Install system dependencies
apt-get update -qq

apt-get install -y -qq \
  fluidsynth fluid-soundfont-gm ffmpeg sox \
  build-essential libasound2-dev libjack-dev \
  portaudio19-dev curl bzip2

# Download Micromamba
if [ ! -x /content/bin/micromamba ]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C /content bin/micromamba

fi

# Create a legacy Python environment
if [ ! -x /content/magenta-env/bin/python ]; then
  /content/bin/micromamba create -y \
    -p /content/magenta-env \
    -c conda-forge python=3.8 pip

fi

# Install Magenta
/content/magenta-env/bin/python -m pip install \
  magenta==2.1.4 \
  protobuf==3.19.6 \
  tensorflow-metadata==1.9.0 \
  bokeh==2.4.3

# Install Gradio and Google Drive downloader
"${1:-python}" -m pip install gradio==5.49.1 gdown==5.2.0

# Verify installations
command -v ffmpeg
command -v fluidsynth
test -f /usr/share/sounds/sf2/FluidR3_GM.sf2
test -x /content/magenta-env/bin/onsets_frames_transcription_transcribe

echo "Environment setup complete."
