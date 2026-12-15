#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

exec uv run --python 3.11 \
  --with "ai-edge-litert>=1.2.0,<1.4.0" \
  --with onnxruntime \
  --with numpy \
  --with pillow \
  python tools/pose_workbench/server.py "$@"
