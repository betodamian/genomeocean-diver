#!/bin/bash
# Launch GenomeOcean Diver locally.
#
#   ./run.sh
#
# Prereqs (one time):
#   python3 -m venv .venv
#   .venv/bin/pip install -r backend/requirements.txt
#
# Optional — free Gemini annotations (get a key at https://aistudio.google.com/):
#   export GEMINI_API_KEY=...
# Optional — real GenomeOcean model for DNA completion + embeddings:
#   export DIVER_USE_REAL_MODEL=1

set -euo pipefail
cd "$(dirname "$0")"

# Load .env if present.
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

# Use the project venv's Python EXPLICITLY (do not rely on PATH — on macOS the system
# Python's uvicorn can shadow the venv's even when the venv is "activated").
VENV_PY="./.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "ERROR: $VENV_PY not found. Create the venv first:"
    echo "    python3 -m venv .venv"
    echo "    .venv/bin/pip install -r backend/requirements.txt"
    exit 1
fi

# Verify dependencies are installed in the venv; give a clear message if not.
if ! "$VENV_PY" -c "import fastapi, uvicorn" 2>/dev/null; then
    echo ">>> Installing dependencies into .venv ..."
    "$VENV_PY" -m pip install -r backend/requirements.txt
fi

PORT="${PORT:-8000}"
provider="rule-based (set GEMINI_API_KEY for free LLM)"
[ -n "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ] && provider="Gemini"
[ -z "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ] && [ -n "${ANTHROPIC_API_KEY:-}" ] && provider="Claude"

echo ">>> GenomeOcean Diver on http://localhost:${PORT}"
echo ">>> Annotations: ${provider}"
echo ">>> GenomeOcean model: $([ -n "${DIVER_USE_REAL_MODEL:-}" ] && echo on || echo 'off (heuristic completion)')"
exec "$VENV_PY" -m uvicorn backend.app:app --reload --port "$PORT"
