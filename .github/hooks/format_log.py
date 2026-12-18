#!/usr/bin/env python3
"""Turns VS Code agent-hook events into a readable chat-log.md.

Called by log-event.sh as:  python3 format_log.py <eventName>   (payload JSON on stdin)

- UserPromptSubmit : writes the prompt, remembers how far the transcript file has got.
- PostToolUse      : remembers any code the AI wrote via a tool (file create/edit, terminal command)
                     as a fallback in case the transcript doesn't contain it.
- Stop             : reads what the assistant wrote since that point from the transcript
                     file and writes it as the response, INCLUDING the code the AI wrote
                     (file creations/edits/patches and terminal commands) as fenced code blocks.
                     Also keeps a full copy of the transcript in chat-logs/transcripts/.
Standard library only. Never prints to stdout (hooks expect JSON there).
"""
import json
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime

EXCLUDED_WORDS = ("tool", "reason", "think")  # record types we don't treat as response text

# ---- settings for code capture (the tool-call format is undocumented, so tweak these if needed) ----
INCLUDE_TERMINAL = True  # also log shell commands the AI ran
TOOL_NAME_KEYS = ("name", "toolName", "tool_name", "tool")
TOOL_ARGS_KEYS = ("input", "arguments", "args", "parameters", "toolInput", "tool_input", "toolArgs", "tool_args")
PATH_KEYS = ("filePath", "file_path", "path", "file", "uri", "filename")
CODE_KEYS = ("content", "code", "newString", "new_string", "newText", "new_text",
             "replacement", "contents", "file_text", "fileText", "new_str")
OLD_KEYS = ("oldString", "old_string", "oldText", "old_text", "old_str")
COMMAND_KEYS = ("command", "cmd", "commandLine")
PATCH_KEYS = ("input", "patch", "diff")
LIST_KEYS = ("edits", "replacements", "changes", "files")
READ_ONLY_PREFIXES = ("read", "search", "grep", "list", "find", "fetch", "get", "open", "view",
                      "semantic", "file_search", "vscode", "ls", "glob")

LANGS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp", ".cs": "csharp",
    ".java": "java", ".rs": "rust", ".go": "go", ".glsl": "glsl", ".vert": "glsl", ".frag": "glsl",
    ".hlsl": "hlsl", ".wgsl": "wgsl", ".sh": "bash", ".json": "json", ".md": "markdown",
    ".html": "html", ".css": "css", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".cmake": "cmake", ".txt": "", ".lua": "lua", ".kt": "kotlin", ".swift": "swift",
}


def log_dir(payload):
    d = os.environ.get("CHAT_LOG_DIR") or os.path.join(pget(payload, "cwd") or os.getcwd(), "chat-logs")
    os.makedirs(d, exist_ok=True)
    return d


def pget(p, *keys, default=None):
    """First non-empty value among several key spellings (snake_case and camelCase payloads)."""
    for k in keys:
        if isinstance(p, dict) and p.get(k) not in (None, ""):
            return p[k]
    return default


def local_time(ts):
    try:
        if isinstance(ts, (int, float)):  # epoch seconds or milliseconds
            secs = ts / 1000.0 if ts > 1e11 else ts
            return datetime.fromtimestamp(secs).strftime("%Y-%m-%d %H:%M:%S")
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts) if ts else datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


# ---- code block rendering ----

def fence(code, lang=""):
    """Fenced block that can't be broken by backticks inside the code."""
    longest = max([len(m) for m in re.findall(r"`+", code)] + [2])
    ticks = "`" * (longest + 1)
    return "%s%s\n%s\n%s" % (ticks, lang, code.rstrip("\n"), ticks)


def lang_for(path):
    return LANGS.get(os.path.splitext(path or "")[1].lower(), "")


def first(d, keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def blocks_from_args(name, args, depth=0):
    """Return a list of markdown snippets (path label + fenced code) for one tool call."""
    if depth > 3:
        return []
    lname = (name or "").lower()
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            # not JSON: probably a raw patch / diff string
            if "patch" in lname or "diff" in lname:
                return ["**Patch** (`%s`)\n\n%s" % (name, fence(args, "diff"))]
            return []
    if not isinstance(args, dict):
        return []

    out = []

    # tools that take a list of edits / files
    for lk in LIST_KEYS:
        if isinstance(args.get(lk), list):
            for item in args[lk]:
                if isinstance(item, dict):
                    merged = dict(item)
                    if not first(merged, PATH_KEYS) and first(args, PATH_KEYS):
                        merged["filePath"] = first(args, PATH_KEYS)
                    out += blocks_from_args(name, merged, depth + 1)
            if out:
                return out

    path = first(args, PATH_KEYS)
    path = path if isinstance(path, str) else ""

    # terminal commands
    command = first(args, COMMAND_KEYS)
    if isinstance(command, str):
        if INCLUDE_TERMINAL:
            out.append("**Terminal command**\n\n%s" % fence(command, "bash"))
        return out

    # skip read-only tools (they have paths but no code to log)
    if lname.startswith(READ_ONLY_PREFIXES):
        return []

    # patch-style tools (apply_patch etc.)
    patch = first(args, PATCH_KEYS)
    if isinstance(patch, str) and ("patch" in lname or "diff" in lname or patch.lstrip().startswith("*** Begin Patch")):
        return ["**Patch** (`%s`)\n\n%s" % (name, fence(patch, "diff"))]

    code = first(args, CODE_KEYS)
    if isinstance(code, str) and code.strip():
        label = "`%s`" % path if path else "(no path)"
        old = first(args, OLD_KEYS)
        action = "edited" if isinstance(old, str) else "written"
        snippet = "**%s** (%s via `%s`)\n\n%s" % (label, action, name, fence(code, lang_for(path)))
        if isinstance(old, str) and old.strip():
            snippet += "\n\n<details><summary>Replaced text</summary>\n\n%s\n\n</details>" % fence(old, lang_for(path))
        out.append(snippet)
    return out


def find_tool_calls(node):
    """Yield (tool_name, args) pairs found anywhere inside a transcript record."""
    if isinstance(node, list):
        for item in node:
            for call in find_tool_calls(item):
                yield call
    elif isinstance(node, dict):
        name = first(node, TOOL_NAME_KEYS)
        args = first(node, TOOL_ARGS_KEYS)
        if isinstance(name, str) and isinstance(args, (dict, str)):
            yield (name, args)
            return
        for v in node.values():
            if isinstance(v, (dict, list)):
                for call in find_tool_calls(v):
                    yield call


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


def assistant_items_since(transcript, offset):
    """Returns ordered list of ('text', str) / ('code', str) items, plus whether any code was found."""
    try:
        with open(transcript, "rb") as f:
            f.seek(offset)
            raw = f.read().decode("utf-8", errors="replace")
    except Exception:
        return []
    items = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        # Copilot-agent event stream: everything before the latest user.message belongs to earlier turns
        if isinstance(rec, dict) and str(rec.get("type", "")).lower() == "user.message":
            items = []
            continue
        if is_assistant(rec):
            for t in texts_from(rec):
                if t and t.strip():
                    items.append(("text", t.strip()))
        # tool calls: look at every record, not just assistant ones
        for name, args in find_tool_calls(rec):
            for block in blocks_from_args(name, args):
                items.append(("code", block))

    # drop duplicates, and text fragments already contained in a longer chunk (streamed partials)
    texts = [t for k, t in items if k == "text"]
    result, seen = [], set()
    for kind, content in items:
        if kind == "text":
            if any(content in other for other in texts if other is not content and len(other) > len(content)):
                continue
        if (kind, content) in seen:
            continue
        seen.add((kind, content))
        result.append((kind, content))
    return result


def render_items(items):
    parts = []
    for kind, content in items:
        parts.append(content)
    return "\n\n".join(parts)


# ---- event handlers ----

def on_session_start(d, p):
    s = load_state(d, pget(p, "session_id", "sessionId", default="unknown"))
    s["model"] = pget(p, "model", default=s.get("model", ""))
    save_state(d, pget(p, "session_id", "sessionId", default="unknown"), s)


def on_prompt(d, p):
    session = pget(p, "session_id", "sessionId", default="unknown")
    s = load_state(d, session)
    tp = pget(p, "transcript_path", "transcriptPath")
    try:
        s["offset"] = os.path.getsize(tp) if tp else 0
    except Exception:
        s["offset"] = 0
    s["pending_code"] = []  # code captured by PostToolUse since the last prompt
    save_state(d, session, s)
    model = s.get("model", "")
    meta = "session %s" % session[:8] + (", model %s" % model if model else "")
    append_md(d, "---\n\n## Prompt  \n*%s (%s)*\n\n%s\n\n" % (local_time(p.get("timestamp")), meta, pget(p, "prompt", "userPrompt", default="")))


def on_post_tool(d, p):
    """Fallback capture: remember code from tool calls in case the transcript lacks it."""
    session = pget(p, "session_id", "sessionId", default="unknown")
    s = load_state(d, session)
    name = first(p, ("tool_name", "toolName", "tool", "name")) or ""
    args = first(p, ("tool_input", "toolInput", "toolArgs", "tool_args", "input", "arguments", "args"))
    if not isinstance(name, str) or args is None:
        return
    blocks = blocks_from_args(name, args)
    if blocks:
        pending = s.get("pending_code", [])
        for b in blocks:
            if b not in pending:
                pending.append(b)
        s["pending_code"] = pending
        save_state(d, session, s)


def on_stop(d, p):
    session = pget(p, "session_id", "sessionId", default="unknown")
    s = load_state(d, session)
    tp = pget(p, "transcript_path", "transcriptPath")
    items = []
    for _ in range(4):  # the transcript may be flushed a moment after Stop fires
        items = assistant_items_since(tp, s.get("offset", 0)) if tp else []
        if items:
            break
        time.sleep(0.5)
    if tp and os.path.exists(tp):
        tdir = os.path.join(d, "transcripts")
        os.makedirs(tdir, exist_ok=True)
        shutil.copyfile(tp, os.path.join(tdir, "%s.jsonl" % session))

    # if the transcript had no code but PostToolUse caught some, append those
    if not any(k == "code" for k, _ in items):
        for b in s.get("pending_code", []):
            items.append(("code", b))
    s["pending_code"] = []
    save_state(d, session, s)

    text = render_items(items)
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
        event = (pget(payload, "hook_event_name", "hookEventName") or arg).lower()
        if event in ("sessionstart",):
            on_session_start(d, payload)
        elif event in ("userpromptsubmit", "userpromptsubmitted"):
            on_prompt(d, payload)
        elif event in ("posttooluse",):
            on_post_tool(d, payload)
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