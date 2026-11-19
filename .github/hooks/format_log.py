#!/usr/bin/env python3
"""Turns VS Code agent-hook events into a readable chat-log.md.

Called by log-event.sh as:  python3 format_log.py <eventName>   (payload JSON on stdin)

- UserPromptSubmit : writes the prompt, remembers how far the transcript file has got.
- Stop             : reads what the assistant wrote since that point from the transcript
                     file and writes it as the response. Also keeps a full copy of the
                     transcript in chat-logs/transcripts/.
Standard library only. Never prints to stdout (hooks expect JSON there).
"""
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime

EXCLUDED_WORDS = ("tool", "reason", "think")  # record types we don't treat as response text


def log_dir(payload):
    d = os.environ.get("CHAT_LOG_DIR") or os.path.join(payload.get("cwd") or os.getcwd(), "chat-logs")
    os.makedirs(d, exist_ok=True)
    return d


def local_time(ts):
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def state_path(d, session):
    return os.path.join(d, ".state-%s.json" % session)


def load_state(d, session):
    try:
        with open(state_path(d, session), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(d, session, state):
    with open(state_path(d, session), "w", encoding="utf-8") as f:
        json.dump(state, f)


def append_md(d, text):
    path = os.path.join(d, "chat-log.md")
    header = "" if os.path.exists(path) else "# Chat log\n\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(header + text)


# ---- transcript parsing (format is undocumented, so this is deliberately tolerant) ----

def texts_from(node):
    """Pull plain text out of a record, skipping tool calls and reasoning."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        out = []
        for item in node:
            out += texts_from(item)
        return out
    if isinstance(node, dict):
        kind = str(node.get("type", "")).lower()
        if any(w in kind for w in EXCLUDED_WORDS):
            return []
        for key in ("text", "content", "message", "data", "value", "parts"):
            if key in node:
                found = texts_from(node[key])
                if found:
                    return found
    return []


def is_assistant(rec):
    if not isinstance(rec, dict):
        return False
    candidates = []
    for key in ("role", "type", "event", "kind", "author", "name"):
        candidates.append(rec.get(key))
    for sub in ("message", "data"):
        if isinstance(rec.get(sub), dict):
            candidates.append(rec[sub].get("role"))
    for c in candidates:
        if isinstance(c, str):
            s = c.lower()
            if "assistant" in s and not any(w in s for w in EXCLUDED_WORDS):
                return True
    return False


def assistant_text_since(transcript, offset):
    try:
        with open(transcript, "rb") as f:
            f.seek(offset)
            raw = f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""
    chunks = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if is_assistant(rec):
            chunks += [t.strip() for t in texts_from(rec) if t and t.strip()]
    # drop exact duplicates and fragments already contained in a longer chunk (streamed partials)
    unique = []
    for c in chunks:
        if any(c in other for other in chunks if other is not c and len(other) > len(c)):
            continue
        if c not in unique:
            unique.append(c)
    return "\n\n".join(unique)


# ---- event handlers ----

def on_session_start(d, p):
    s = load_state(d, p.get("session_id", "unknown"))
    s["model"] = p.get("model", s.get("model", ""))
    save_state(d, p.get("session_id", "unknown"), s)


def on_prompt(d, p):
    session = p.get("session_id", "unknown")
    s = load_state(d, session)
    tp = p.get("transcript_path")
    try:
        s["offset"] = os.path.getsize(tp) if tp else 0
    except Exception:
        s["offset"] = 0
    save_state(d, session, s)
    model = s.get("model", "")
    meta = "session %s" % session[:8] + (", model %s" % model if model else "")
    append_md(d, "---\n\n## Prompt  \n*%s (%s)*\n\n%s\n\n" % (local_time(p.get("timestamp")), meta, p.get("prompt", "")))


def on_stop(d, p):
    session = p.get("session_id", "unknown")
    s = load_state(d, session)
    tp = p.get("transcript_path")
    text = ""
    for _ in range(4):  # the transcript may be flushed a moment after Stop fires
        text = assistant_text_since(tp, s.get("offset", 0)) if tp else ""
        if text:
            break
        time.sleep(0.5)
    if tp and os.path.exists(tp):
        tdir = os.path.join(d, "transcripts")
        os.makedirs(tdir, exist_ok=True)
        shutil.copyfile(tp, os.path.join(tdir, "%s.jsonl" % session))
    if not text:
        text = ("*(response text could not be extracted - the full conversation is saved in "
                "transcripts/%s.jsonl)*" % session)
    append_md(d, "## Response  \n*%s*\n\n%s\n\n" % (local_time(p.get("timestamp")), text))


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    payload = {}
    d = None
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        d = log_dir(payload)
        event = (payload.get("hook_event_name") or arg).lower()
        if event in ("sessionstart",):
            on_session_start(d, payload)
        elif event in ("userpromptsubmit", "userpromptsubmitted"):
            on_prompt(d, payload)
        elif event in ("stop", "agentstop"):
            on_stop(d, payload)
    except Exception:
        try:
            base = d or os.environ.get("CHAT_LOG_DIR") or os.getcwd()
            with open(os.path.join(base, "format-errors.log"), "a", encoding="utf-8") as f:
                f.write(datetime.now().isoformat() + "\n" + traceback.format_exc() + "\n")
        except Exception:
            pass


if __name__ == "__main__":
    main()
