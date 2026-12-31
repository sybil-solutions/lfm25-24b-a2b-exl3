#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
echo "Setup complete! Run: .venv/bin/python serve.py --model-dir ~/models/lfm25-24b-a2b-exl3-4.0bpw --port 8080"
