#!/usr/bin/env bash
# Called by the hook config:  bash .github/hooks/log-event.sh <eventName>
# 1. Always appends the raw payload to chat-logs/hook-raw.jsonl (safety net).
# 2. If python3 is available, also builds the readable chat-logs/chat-log.md.

event="${1:-unknown}"
here="$(cd "$(dirname "$0")" && pwd)"
dir="${CHAT_LOG_DIR:-$(pwd)/chat-logs}"
export CHAT_LOG_DIR="$dir"
mkdir -p "$dir"

payload="$(cat)"
if [ -z "$payload" ]; then
  payload="null"
fi

printf '{"loggedAt":"%s","event":"%s","payload":%s}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$event" "$payload" >> "$dir/hook-raw.jsonl"

if command -v python3 >/dev/null 2>&1; then
  printf '%s' "$payload" | python3 "$here/format_log.py" "$event" 2>>"$dir/format-errors.log" || true
else
  echo "$(date -u +%FT%TZ) python3 not found: only hook-raw.jsonl is being written" >> "$dir/format-errors.log"
fi

# Hooks expect a single JSON object on stdout; {} means "no changes".
echo '{}'
