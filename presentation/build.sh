#!/usr/bin/env bash
# Rebuild slides.html, slide PNGs, TTS narration and boots-3min.mp4 from script.md + build/slides.src.html.
# Usage: ./build.sh [--voice Samantha] [--rate 178] [--skip voice]   (needs ffmpeg, macOS say, Playwright)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/Volumes/WORK000_CRISPAI/ENVS/VANILLA/bin/python}"
[ -x "$PY" ] || PY=python3
exec "$PY" build/build.py "$@"
