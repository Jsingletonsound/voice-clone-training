#!/bin/bash
# One-time setup: a Python environment with the pinned versions in code/requirements.txt, and an
# ffmpeg the scripts can call (from imageio-ffmpeg, so nothing else needs installing).
#   bash tools/setup.sh
#   source .venv/bin/activate
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r code/requirements.txt
ln -sf "$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv/bin/ffmpeg
.venv/bin/ffmpeg -version | head -1
echo "Ready. Run: source .venv/bin/activate"
