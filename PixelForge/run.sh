#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "Starting PixelForge Studio at http://localhost:8000"
python -m uvicorn server:app --port 8000
