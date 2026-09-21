#!/usr/bin/env bash
# Start the GoraPakora server. Pass --tunnel to also expose it over HTTPS for phones.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
[ -d .venv ] || { echo "No .venv — run: python3 -m venv .venv && .venv/bin/pip install -r server/requirements.txt"; exit 1; }
[ -f .env ] || echo "note: no .env — lab mode works, chat mode needs GEMINI_API_KEY"

if [ "${1:-}" = "--tunnel" ]; then
  command -v cloudflared >/dev/null || { echo "cloudflared not found — brew install cloudflared"; exit 1; }
  ( sleep 3; cloudflared tunnel --url "http://localhost:$PORT" ) &
  trap 'kill 0' EXIT
fi

echo "GoraPakora → http://localhost:$PORT"
exec .venv/bin/python -m uvicorn app:app --app-dir server --host 0.0.0.0 --port "$PORT"
