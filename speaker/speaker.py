#!/usr/bin/env python3
"""Claude Speaker — listen to your latest Claude Code response.

Watches ~/.claude/projects/**/*.jsonl (all projects, all sessions), extracts the
final assistant text of each turn, and serves a tiny web app that reads it aloud
via Gemini TTS with a word-level cursor.

Pure Python stdlib — no dependencies. Run: python3 speaker.py
"""

import array
import base64
import hashlib
import json
import os
import queue
import re
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError

SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------- config ----

def _load_env_file(path):
    try:
        text = Path(path).read_text()
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)


_load_env_file(SCRIPT_DIR / ".env")
if os.environ.get("WORKSPACE"):
    _load_env_file(Path(os.environ["WORKSPACE"]) / ".env")

CFG = {
    "host": os.environ.get("SPEAKER_HOST", "127.0.0.1"),
    "port": int(os.environ.get("SPEAKER_PORT", "8484")),
    "claude_dir": Path(os.environ.get(
        "SPEAKER_CLAUDE_DIR", str(Path.home() / ".claude" / "projects"))),
    "model": os.environ.get("SPEAKER_TTS_MODEL", "gemini-3.1-flash-tts-preview"),
    "voice": os.environ.get("SPEAKER_VOICE", "Zephyr"),
    "api_key": os.environ.get("GEMINI_API_KEY", ""),
    "openai_key": os.environ.get("OPENAI_API_KEY", ""),
    "token": os.environ.get("SPEAKER_TOKEN", ""),
    "warm": os.environ.get("SPEAKER_WARM", "1").lower() not in ("0", "false", ""),
    "pcm_rate": int(os.environ.get("SPEAKER_PCM_RATE", "24000")),
    "style": os.environ.get("SPEAKER_STYLE", ""),
    "cache_dir": Path(os.environ.get(
        "SPEAKER_CACHE", str(Path.home() / ".cache" / "claude-speaker"))),
}

FIRST_CHUNK_CHARS = 200   # small first chunk => fast time-to-first-audio
CHUNK_CHARS = 450
HARD_SENTENCE_CAP = 700
HISTORY_MAX = 50

# Selectable TTS models. Prices are APPROXIMATE cost per minute of generated
# audio, derived from provider list prices — edit as pricing changes.
MODELS = [
    {"id": "gemini-3.1-flash-tts-preview", "provider": "gemini",
     "label": "Gemini 3.1 Flash TTS", "price": "~$0.015/min"},
    {"id": "gemini-2.5-flash-preview-tts", "provider": "gemini",
     "label": "Gemini 2.5 Flash TTS", "price": "~$0.015/min"},
    {"id": "gemini-2.5-pro-preview-tts", "provider": "gemini",
     "label": "Gemini 2.5 Pro TTS", "price": "~$0.03/min"},
    {"id": "gpt-4o-mini-tts", "provider": "openai",
     "label": "GPT-4o mini TTS", "price": "~$0.015/min"},
    {"id": "tts-1", "provider": "openai",
     "label": "OpenAI tts-1", "price": "~$0.015/min"},
    {"id": "tts-1-hd", "provider": "openai",
     "label": "OpenAI tts-1-hd", "price": "~$0.03/min"},
]


def model_info(mid):
    return next((m for m in MODELS if m["id"] == mid), None)


# a custom SPEAKER_TTS_MODEL from .env becomes selectable too
if CFG["model"] and not model_info(CFG["model"]):
    MODELS.insert(0, {
        "id": CFG["model"],
        "provider": "openai" if CFG["model"].startswith(("gpt", "tts"))
                    else "gemini",
        "label": CFG["model"], "price": "?"})


# ------------------------------------------------- text -> speakable items ----
# A response becomes an ordered list of items:
#   {"t": "code",  "text": ...}                              displayed, not spoken
#   {"t": "chunk", "id": n, "text": ..., "style": "p|h|li", "nb": bool}
# Chunk ids are the unit of TTS synthesis, caching and playback.

_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1", re.S)
_ITAL_RE = re.compile(r"(?<![\w*])([*_])([^*_\n]+)\1(?![\w*])")
_SENT_RE = re.compile(r"(?<=[.!?…])\s+|(?<=[:;])\s+(?=[A-Z0-9])")
_FENCE_SPLIT_RE = re.compile(r"(```[^\n]*\n.*?(?:```|\Z))", re.S)


def _strip_inline_md(s):
    s = _LINK_RE.sub(r"\1", s)
    s = _BOLD_RE.sub(r"\2", s)
    s = _ITAL_RE.sub(r"\2", s)
    return s.replace("`", "")


def _split_table_row(line):
    s = line.strip().replace("\\|", "\x00")   # protect escaped pipes
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [_strip_inline_md(c.strip()).replace("\x00", "|")
            for c in s.split("|")]


def _is_table_sep(line):
    s = line.strip()
    return "-" in s and bool(re.fullmatch(r"\|?[\s:|\-]+\|?", s))


def _looks_like_row(line):
    s = line.strip()
    return s.startswith("|") or s.count("|") >= 2


def _parse_table(lines):
    """(header_cells_or_None, data_rows) from a run of markdown table lines."""
    rows, sep_seen = [], False
    for i, ln in enumerate(lines):
        if _is_table_sep(ln):
            if i <= 1:
                sep_seen = True
            continue
        rows.append(_split_table_row(ln))
    if not rows or (not sep_seen and len(rows) < 2):
        return None
    ncols = max(len(r) for r in rows)
    if ncols < 2:
        return None
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    header = rows[0] if sep_seen and len(rows) > 1 else None
    return header, (rows[1:] if header else rows)


def _block_units(block):
    """Split a prose block into (style, payload) units: paragraphs, headings,
    bullets, and tables (payload = (header, rows))."""
    units, cur = [], []

    def flush():
        if cur:
            units.append(("p", " ".join(cur)))
            cur.clear()

    lines = [re.sub(r"^>\s?", "", ln.strip()) for ln in block.split("\n")]
    i = 0
    while i < len(lines):
        s = lines[i]
        if not s:
            i += 1
            continue
        if _looks_like_row(s) or _is_table_sep(s):
            run = []
            while i < len(lines) and lines[i] and \
                    (_looks_like_row(lines[i]) or _is_table_sep(lines[i])):
                run.append(lines[i])
                i += 1
            table = _parse_table(run)
            if table:
                flush()
                units.append(("table", table))
            else:   # pipes in prose, or a stray separator — keep the prose
                cur.extend(ln for ln in run if not _is_table_sep(ln))
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", s)
        if m:
            flush()
            units.append(("h", m.group(2)))
            i += 1
            continue
        m = re.match(r"^([-*+]|\d{1,3}[.)])\s+(.*)", s)
        if m:
            flush()
            units.append(("li", m.group(2)))
            i += 1
            continue
        if re.match(r"^[\s:\-–—_*]+$", s):   # horizontal rules
            i += 1
            continue
        cur.append(s)
        i += 1
    flush()
    return units


def _sentences(s):
    return [p.strip() for p in _SENT_RE.split(s) if p and p.strip()]


def prepare(text):
    items = []
    cid = 0

    def emit(chunk_text, style, nb):
        nonlocal cid
        items.append({"t": "chunk", "id": cid, "text": chunk_text,
                      "style": style, "nb": nb})
        cid += 1

    for part in _FENCE_SPLIT_RE.split(text):
        if not part or not part.strip():
            continue
        if part.startswith("```"):
            body = re.sub(r"^```[^\n]*\n?", "", part)
            body = re.sub(r"\n?```\s*$", "", body)
            if body.strip():
                items.append({"t": "code", "text": body.rstrip("\n")})
            continue
        for block in re.split(r"\n\s*\n", part):
            if not block.strip():
                continue
            for style, unit in _block_units(block):
                if style == "table":
                    header, rows = unit
                    if header:
                        hdr = [h for h in header if h]
                        items.append({"t": "chunk", "id": cid, "style": "th",
                                      "text": "Table with columns: "
                                              + ", ".join(hdr) + ".",
                                      "cells": header, "nb": True})
                        cid += 1
                    for row in rows:
                        if header:
                            pairs = [(f"{h}: {c}" if h else c)
                                     for h, c in zip(header, row) if c]
                            spoken = ". ".join(pairs)
                        else:
                            spoken = ", ".join(c for c in row if c)
                        items.append({"t": "chunk", "id": cid, "style": "tr",
                                      "text": (spoken or "empty row") + ".",
                                      "cells": row, "nb": False})
                        cid += 1
                    continue
                unit_text = _strip_inline_md(unit).strip()
                if not unit_text:
                    continue
                cur, nb = "", True
                for sen in _sentences(unit_text):
                    while len(sen) > HARD_SENTENCE_CAP:
                        cut = sen.rfind(" ", 200, HARD_SENTENCE_CAP)
                        cut = cut if cut > 0 else HARD_SENTENCE_CAP
                        if cur:
                            emit(cur, style, nb)
                            cur, nb = "", False
                        emit(sen[:cut], style, nb)
                        nb = False
                        sen = sen[cut:].strip()
                    if not sen:
                        continue
                    target = FIRST_CHUNK_CHARS if cid == 0 else CHUNK_CHARS
                    if cur and len(cur) + len(sen) + 1 > target:
                        emit(cur, style, nb)
                        cur, nb = sen, False
                    else:
                        cur = (cur + " " + sen).strip()
                if cur:
                    emit(cur, style, nb)
    return items


# ------------------------------------------------------- transcript parsing ----

class LineParser:
    """Feeds on JSONL lines from one transcript; yields finalized responses.

    Claude Code writes one line per API message. A message that contains a
    tool_use block is an interim narration ("Let me check..."); a text-only
    assistant message is the response the user actually reads. Lines belonging
    to one message share message.id, so we group by it and finalize when a
    different line arrives — or, for the last message of a turn (which nothing
    follows), when the file has been quiet for a moment (flush()).
    """

    def __init__(self, path):
        self.path = str(path)
        self.pending = None          # {'mid', 'texts', 'tool', 'meta'}
        self.last_flushed_mid = None

    def _meta(self, obj):
        cwd = obj.get("cwd") or ""
        project = os.path.basename(cwd.rstrip("/")) if cwd else \
            os.path.basename(os.path.dirname(self.path))
        return {
            "ts": obj.get("timestamp") or "",
            "session": (obj.get("sessionId") or "")[:8],
            "cwd": cwd,
            "project": project or "unknown",
        }

    def feed(self, line):
        """Returns a finalized record dict, or None."""
        line = line.strip()
        if not line:
            return None
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            return None
        if obj.get("isSidechain"):
            return None
        finalized = None
        if obj.get("type") != "assistant":
            finalized = self.flush()
            return finalized
        msg = obj.get("message") or {}
        if msg.get("model") == "<synthetic>":
            return None
        content = msg.get("content")
        if not isinstance(content, list):
            return None
        texts = [b.get("text", "") for b in content
                 if isinstance(b, dict) and b.get("type") == "text"
                 and (b.get("text") or "").strip()]
        has_tool = any(isinstance(b, dict) and b.get("type") == "tool_use"
                       for b in content)
        mid = msg.get("id") or obj.get("uuid") or ""
        if self.pending and self.pending["mid"] != mid:
            finalized = self.flush()
        if self.pending is None:
            self.pending = {"mid": mid, "texts": [], "tool": False,
                            "meta": self._meta(obj)}
        self.pending["texts"].extend(texts)
        self.pending["tool"] = self.pending["tool"] or has_tool
        return finalized

    def flush(self):
        p, self.pending = self.pending, None
        if not p or p["tool"] or not p["texts"]:
            return None
        if p["mid"] == self.last_flushed_mid:
            return None
        self.last_flushed_mid = p["mid"]
        text = "\n\n".join(p["texts"]).strip()
        if not text:
            return None
        return {"id": p["mid"], "text": text, **p["meta"]}


def make_record(raw):
    preview = re.sub(r"\s+", " ", _strip_inline_md(raw["text"]))[:110]
    return {
        "id": raw["id"], "ts": raw["ts"], "project": raw["project"],
        "session": raw["session"], "cwd": raw["cwd"], "text": raw["text"],
        "preview": preview, "items": prepare(raw["text"]),
    }


# ------------------------------------------------------- session browsing ----

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._\-]+$")
_browse_lock = threading.Lock()
_meta_cache = {}                 # small titles/cwd cache, keyed by path
_session_cache = OrderedDict()   # path -> ((mtime, size), payload)
SESSION_CACHE_MAX = 8


def _safe_project_dir(name):
    if not name or not _SAFE_NAME.match(name):
        return None
    d = CFG["claude_dir"] / name
    try:
        if d.is_dir() and d.parent.resolve() == CFG["claude_dir"].resolve():
            return d
    except OSError:
        pass
    return None


def _first_json_lines(path, max_bytes=65536, max_lines=80):
    out = []
    try:
        with open(path, "rb") as f:
            data = f.read(max_bytes)
    except OSError:
        return out
    for bline in data.split(b"\n")[:max_lines]:
        try:
            out.append(json.loads(bline.decode("utf-8", "replace")))
        except ValueError:
            continue
    return out


def _clean_user_text(text):
    text = re.sub(r"<system-reminder>.*?</system-reminder>", "", text, flags=re.S)
    text = re.sub(r"<local-command-stdout>.*?</local-command-stdout>", "", text,
                  flags=re.S)
    if "<command-name>" in text:
        name = re.search(r"<command-name>(.*?)</command-name>", text, re.S)
        args = re.search(r"<command-args>(.*?)</command-args>", text, re.S)
        text = ((name.group(1).strip() if name else "")
                + (" " + args.group(1).strip()
                   if args and args.group(1).strip() else ""))
    return text.strip()


def _user_text(obj):
    """Extract the human-typed text of a user line; None for meta/tool noise."""
    if obj.get("isMeta"):
        return None
    msg = obj.get("message") or {}
    c = msg.get("content")
    if isinstance(c, str):
        text = c
    elif isinstance(c, list):
        text = "\n\n".join(b.get("text", "") for b in c
                           if isinstance(b, dict) and b.get("type") == "text")
    else:
        return None
    return _clean_user_text(text) or None


def list_projects():
    out = []
    try:
        dirs = [d for d in CFG["claude_dir"].iterdir() if d.is_dir()]
    except OSError:
        return out
    for d in dirs:
        try:
            files = list(d.glob("*.jsonl"))
            if not files:
                continue
            newest = max(f.stat().st_mtime for f in files)
        except OSError:
            continue
        key = (newest, len(files))
        with _browse_lock:
            hit = _meta_cache.get(str(d))
        if hit and hit[0] == key:
            cwd = hit[1]
        else:
            cwd = ""
            try:
                by_age = sorted(files, key=lambda p: p.stat().st_mtime,
                                reverse=True)
            except OSError:
                by_age = files
            for p in by_age[:2]:
                for obj in _first_json_lines(p, 16384, 10):
                    if obj.get("cwd"):
                        cwd = obj["cwd"]
                        break
                if cwd:
                    break
            with _browse_lock:
                _meta_cache[str(d)] = (key, cwd)
        name = os.path.basename(cwd.rstrip("/")) if cwd else d.name.lstrip("-")
        out.append({"dir": d.name, "name": name or d.name, "cwd": cwd,
                    "sessions": len(files), "mtime": newest})
    out.sort(key=lambda p: -p["mtime"])
    return out


def list_sessions(d):
    out = []
    for f in d.glob("*.jsonl"):
        try:
            st = f.stat()
        except OSError:
            continue
        key = (st.st_mtime, st.st_size)
        with _browse_lock:
            hit = _meta_cache.get(str(f))
        if hit and hit[0] == key:
            title = hit[1]
        else:
            title, first_user, first_cmd = "", "", ""
            for obj in _first_json_lines(f):
                if obj.get("type") == "summary" and obj.get("summary"):
                    title = obj["summary"]
                elif (not first_user and obj.get("type") == "user"
                      and not obj.get("isSidechain")):
                    t = _user_text(obj)
                    if t:
                        t = re.sub(r"\s+", " ", t)
                        if t.startswith("/") and not first_cmd:
                            first_cmd = t   # slash command — weak title
                        elif not t.startswith("/"):
                            first_user = t
            title = (title or first_user or first_cmd or f.stem)[:120]
            with _browse_lock:
                _meta_cache[str(f)] = (key, title)
                if len(_meta_cache) > 2000:
                    _meta_cache.clear()
        out.append({"file": f.stem, "title": title,
                    "mtime": st.st_mtime, "size": st.st_size})
    out.sort(key=lambda s: -s["mtime"])
    return out


def parse_session(d, stem):
    """Full conversation of one session, as alternating turns.

    Everything Claude says between two of your prompts is merged into ONE
    assistant block (one playable record, spoken without stopping); tool-call
    runs inside a turn become small non-spoken notes within that block. Tool
    runs with no text at all become standalone dividers."""
    path = d / (stem + ".jsonl")
    try:
        st = path.stat()
    except OSError:
        return None
    ck = (st.st_mtime, st.st_size)
    with _browse_lock:
        hit = _session_cache.get(str(path))
        if hit and hit[0] == ck:
            _session_cache.move_to_end(str(path))
            return hit[1]

    msgs, title, first_user = [], "", ""
    pend_tools = 0   # tool calls not yet attached to a text segment
    turn = None      # merged assistant turn being built
    cur = None       # current assistant API message (lines sharing message.id)

    def flush_tools_divider():
        nonlocal pend_tools
        if pend_tools:
            msgs.append({"role": "tools", "n": pend_tools})
            pend_tools = 0

    def close_cur():
        # fold the finished assistant message into the open turn
        nonlocal cur, pend_tools, turn
        if not cur:
            return
        text = "\n\n".join(cur["texts"]).strip()
        if text:
            if turn is None:
                turn = {"id": "turn-" + cur["mid"], "ts": cur["ts"],
                        "items": [], "cid": 0}
            if pend_tools:
                turn["items"].append({
                    "t": "note",
                    "text": f"⚙ {pend_tools} tool call"
                            + ("s" if pend_tools > 1 else "")})
                pend_tools = 0
            for it in prepare(text):
                if it["t"] == "chunk":
                    it["id"] = turn["cid"]
                    turn["cid"] += 1
                turn["items"].append(it)
        pend_tools += cur["tools"]
        cur = None

    def close_turn():
        nonlocal turn
        close_cur()
        if turn:
            turn.pop("cid", None)
            msgs.append({"role": "assistant", **turn})
            turn = None

    try:
        with open(path, "rb") as f:
            for bline in f:
                try:
                    obj = json.loads(bline.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if obj.get("isSidechain"):
                    continue
                t = obj.get("type")
                if t == "summary":
                    title = obj.get("summary") or title
                    continue
                if t == "assistant":
                    msg = obj.get("message") or {}
                    if msg.get("model") == "<synthetic>":
                        continue
                    content = msg.get("content")
                    if not isinstance(content, list):
                        continue
                    mid = msg.get("id") or obj.get("uuid") or ""
                    if cur and cur["mid"] != mid:
                        close_cur()
                    if cur is None:
                        cur = {"mid": mid, "texts": [], "tools": 0,
                               "ts": obj.get("timestamp") or ""}
                    cur["texts"] += [b.get("text", "") for b in content
                                     if isinstance(b, dict)
                                     and b.get("type") == "text"
                                     and (b.get("text") or "").strip()]
                    cur["tools"] += sum(1 for b in content
                                        if isinstance(b, dict)
                                        and b.get("type") == "tool_use")
                    continue
                close_cur()   # any other line type ends the assistant message
                if t == "user":
                    text = _user_text(obj)
                    if text:              # a real prompt ends Claude's turn
                        close_turn()
                        flush_tools_divider()
                        if not first_user:
                            first_user = re.sub(r"\s+", " ", text)
                        msgs.append({"role": "user",
                                     "id": obj.get("uuid") or "",
                                     "ts": obj.get("timestamp") or "",
                                     "items": prepare(text)})
    except OSError:
        return None
    close_turn()
    flush_tools_divider()

    payload = {"file": stem, "title": (title or first_user or stem)[:120],
               "mtime": st.st_mtime, "messages": msgs}
    with _browse_lock:
        _session_cache[str(path)] = (ck, payload)
        _session_cache.move_to_end(str(path))
        while len(_session_cache) > SESSION_CACHE_MAX:
            _session_cache.popitem(last=False)
    return payload


# ------------------------------------------------------------------- bus ----

REGISTRY_MAX = 4000


class Bus:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = []          # oldest -> newest, records with items
        self.registry = OrderedDict()   # rid -> record-ish {'id','items',...}
        self.clients = []          # SSE client queues
        self.started = time.time()

    def _register_locked(self, rec):
        self.registry[rec["id"]] = rec
        self.registry.move_to_end(rec["id"])
        while len(self.registry) > REGISTRY_MAX:
            self.registry.popitem(last=False)

    def register_items(self, rid, items):
        """Make a browsed message playable via /tts."""
        with self.lock:
            existing = self.registry.get(rid)
            if existing is None or "text" not in existing:
                self._register_locked({"id": rid, "items": items})
            else:
                self.registry.move_to_end(rid)

    def publish(self, raw, live=True):
        record = make_record(raw)
        with self.lock:
            updated = False
            for i, r in enumerate(self.history):
                if r["id"] == record["id"]:
                    if len(record["text"]) <= len(r["text"]):
                        return  # duplicate or shorter — ignore
                    self.history[i] = record
                    updated = True
                    break
            if not updated:
                self.history.append(record)
                del self.history[:-HISTORY_MAX]
            self._register_locked(record)
            clients = list(self.clients)
        if live:
            event = {"type": "response", "update": updated, "record": record}
            data = json.dumps(event)
            for q in clients:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass
            if clients and CFG["warm"] and provider_key(provider_of(CFG["model"])):
                threading.Thread(target=self._warm, args=(record,),
                                 daemon=True).start()

    def _warm(self, record):
        first = next((i for i in record["items"] if i["t"] == "chunk"), None)
        if first:
            try:
                tts_cached(first["text"], CFG["voice"], CFG["model"])
            except Exception as e:
                log(f"warm-synthesis failed: {e}")

    def latest(self):
        with self.lock:
            return self.history[-1] if self.history else None

    def get(self, rid):
        with self.lock:
            r = self.registry.get(rid)
            if r is not None:
                self.registry.move_to_end(rid)
            return r

    def light_history(self):
        with self.lock:
            return [{k: r[k] for k in ("id", "ts", "project", "session", "preview")}
                    for r in self.history]

    def add_client(self):
        q = queue.Queue(maxsize=64)
        with self.lock:
            self.clients.append(q)
        return q

    def remove_client(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


# --------------------------------------------------------------- watcher ----

BACKFILL_FILES = 8
BACKFILL_BYTES = 300_000
QUIET_FLUSH_SEC = 0.8
POLL_SEC = 0.4


class Watcher(threading.Thread):
    def __init__(self, bus):
        super().__init__(daemon=True)
        self.bus = bus
        self.files = {}   # path -> {'offset', 'buf', 'parser', 'last_data'}
        self.n_files = 0

    def _scan_paths(self):
        root = CFG["claude_dir"]
        try:
            return [p for d in root.iterdir() if d.is_dir()
                    for p in d.glob("*.jsonl")]
        except OSError:
            return []

    def _backfill(self):
        paths = self._scan_paths()
        stats = []
        for p in paths:
            try:
                st = p.stat()
            except OSError:
                continue
            stats.append((st.st_mtime, st.st_size, p))
        stats.sort(reverse=True)
        seeds = []
        for mtime, size, p in stats:
            state = {"offset": size, "buf": b"", "parser": LineParser(p),
                     "last_data": 0.0}
            self.files[str(p)] = state
            if len(seeds) < BACKFILL_FILES:
                rec = self._read_tail_record(p, size)
                if rec:
                    seeds.append(rec)
        seeds.sort(key=lambda r: r["ts"])
        for rec in seeds:
            self.bus.publish(rec, live=False)
        self.n_files = len(self.files)
        latest = self.bus.latest()
        if latest:
            log(f"backfilled {len(seeds)} responses from {self.n_files} transcripts; "
                f"latest: [{latest['project']}] {latest['preview'][:60]!r}")
        else:
            log(f"watching {self.n_files} transcripts (no prior responses found)")

    def _read_tail_record(self, path, size):
        parser = LineParser(path)
        last = None
        try:
            with open(path, "rb") as f:
                if size > BACKFILL_BYTES:
                    f.seek(size - BACKFILL_BYTES)
                    f.readline()  # drop partial line
                for bline in f:
                    try:
                        rec = parser.feed(bline.decode("utf-8", "replace"))
                    except Exception:
                        rec = None
                    if rec:
                        last = rec
        except OSError:
            return None
        return parser.flush() or last

    def run(self):
        try:
            self._backfill()
        except Exception as e:
            log(f"backfill error: {e}")
        while True:
            try:
                self._tick()
            except Exception as e:
                log(f"watcher error: {e}")
            time.sleep(POLL_SEC)

    def _tick(self):
        now = time.time()
        paths = self._scan_paths()
        self.n_files = len(paths)
        for p in paths:
            key = str(p)
            try:
                size = p.stat().st_size
            except OSError:
                continue
            state = self.files.get(key)
            if state is None:
                # new session file: read it from the start
                state = {"offset": 0, "buf": b"", "parser": LineParser(p),
                         "last_data": 0.0}
                self.files[key] = state
            if size < state["offset"]:      # truncated/rewritten
                state.update(offset=0, buf=b"", parser=LineParser(p))
            if size > state["offset"]:
                with open(p, "rb") as f:
                    f.seek(state["offset"])
                    data = f.read(size - state["offset"])
                state["offset"] = size
                state["last_data"] = now
                buf = state["buf"] + data
                *lines, rest = buf.split(b"\n")
                state["buf"] = rest
                for bline in lines:
                    rec = state["parser"].feed(bline.decode("utf-8", "replace"))
                    if rec:
                        self.bus.publish(rec)
            elif (state["parser"].pending and state["last_data"]
                  and now - state["last_data"] > QUIET_FLUSH_SEC):
                rec = state["parser"].flush()
                if rec:
                    self.bus.publish(rec)


# ------------------------------------------------------------------- tts ----

_tts_mem = {}
_tts_lock = threading.Lock()
_tts_inflight = {}   # key -> threading.Event


class TTSError(Exception):
    def __init__(self, msg, status=502):
        super().__init__(msg)
        self.status = status


def _pcm_to_wav(pcm, rate, channels=1, width=2):
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1,
        channels, rate, rate * channels * width, channels * width, width * 8,
        b"data", len(pcm))
    return header + pcm


def _parse_audio_mime(mime):
    """'audio/L16;codec=pcm;rate=24000' -> (bits_per_sample, rate)."""
    bits, rate = 16, CFG["pcm_rate"]
    for param in (mime or "").split(";"):
        param = param.strip().lower()
        if param.startswith("rate="):
            try:
                rate = int(param.split("=", 1)[1])
            except (ValueError, IndexError):
                pass
        elif param.startswith("audio/l"):
            try:
                bits = int(param[7:])
            except ValueError:
                pass
    return bits, rate


def _find_inline_audio(payload):
    """Collect base64 audio parts + mime from a generateContent response."""
    datas, mime = [], ""
    try:
        parts = payload["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        parts = []
    for p in parts or []:
        d = (p or {}).get("inlineData") or {}
        if d.get("data"):
            datas.append(d["data"])
            mime = mime or d.get("mimeType", "")
    if datas:
        return datas, mime
    # tolerant fallback: deep-scan for the largest data blob
    best = [None, ""]

    def walk(o):
        if isinstance(o, dict):
            data = o.get("data")
            if isinstance(data, str) and len(data) > 1000 and \
                    (best[0] is None or len(data) > len(best[0])):
                best[0] = data
                best[1] = o.get("mimeType") or o.get("mime_type") or ""
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(payload)
    return ([best[0]] if best[0] else []), best[1]


def _gemini_call(text, voice, model):
    if CFG["style"]:
        text = CFG["style"].rstrip() + " " + text
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    body = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "temperature": 1,
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {
                "prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json",
        "x-goog-api-key": CFG["api_key"],
    })
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.load(resp)
    except HTTPError as e:
        detail = ""
        try:
            err = json.loads(e.read().decode("utf-8", "replace"))
            detail = err.get("error", {}).get("message", "") or json.dumps(err)[:300]
        except Exception:
            pass
        raise TTSError(f"Gemini API {e.code}: {detail or e.reason}",
                       status=e.code if e.code in (429, 400, 401, 403) else 502)
    except URLError as e:
        raise TTSError(f"cannot reach Gemini API: {e.reason}", status=502)
    datas, mime = _find_inline_audio(payload)
    if not datas:
        raise TTSError("no audio in Gemini response: "
                       + json.dumps(payload)[:300], status=502)
    raw = b"".join(base64.b64decode(d) for d in datas)
    if "wav" in (mime or "").lower():
        return raw
    bits, rate = _parse_audio_mime(mime)
    return _pcm_to_wav(raw, rate, width=max(1, bits // 8))


def _openai_call(text, voice, model):
    body = {"model": model, "voice": voice, "input": text,
            "response_format": "wav"}
    if CFG["style"] and model.startswith("gpt"):   # tts-1* reject instructions
        body["instructions"] = CFG["style"]
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {CFG['openai_key']}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()   # raw WAV bytes
    except HTTPError as e:
        detail = ""
        try:
            err = json.loads(e.read().decode("utf-8", "replace"))
            detail = err.get("error", {}).get("message", "") or json.dumps(err)[:300]
        except Exception:
            pass
        raise TTSError(f"OpenAI API {e.code}: {detail or e.reason}",
                       status=e.code if e.code in (429, 400, 401, 403) else 502)
    except URLError as e:
        raise TTSError(f"cannot reach OpenAI API: {e.reason}", status=502)


def provider_of(model):
    info = model_info(model)
    return info["provider"] if info else "gemini"


def provider_key(provider):
    return CFG["openai_key"] if provider == "openai" else CFG["api_key"]


def _synthesize(text, voice, model):
    if provider_of(model) == "openai":
        return _openai_call(text, voice, model)
    return _gemini_call(text, voice, model)


def tts_key(text, voice, model):
    return hashlib.sha256(
        f"{model}|{voice}|{CFG['style']}|{text}".encode()).hexdigest()


_timing_cache = OrderedDict()
_timing_lock = threading.Lock()


def analyze_wav(key, wav):
    """Measure lead/tail silence and inter-speech pauses (10ms RMS windows).

    The client anchors the word cursor to these measured pauses at punctuation
    boundaries — far more accurate than proportional estimation."""
    with _timing_lock:
        hit = _timing_cache.get(key)
        if hit is not None:
            return hit
    try:   # locate fmt/data chunks properly — layouts differ across providers
        fi = wav.index(b"fmt ", 12)
        channels = struct.unpack_from("<H", wav, fi + 10)[0] or 1
        rate = struct.unpack_from("<I", wav, fi + 12)[0]
        bits = struct.unpack_from("<H", wav, fi + 22)[0]
        di = wav.index(b"data", fi)
        size = struct.unpack_from("<I", wav, di + 4)[0]
        data = wav[di + 8: di + 8 + size] if size else wav[di + 8:]
        if bits != 16:
            return None
        samples = array.array("h")
        samples.frombytes(data[: len(data) - (len(data) % 2)])
        if channels > 1:
            samples = samples[::channels]   # left channel is enough
    except (struct.error, ValueError):
        return None
    if not rate or len(samples) < rate // 10:
        return None
    win = max(1, rate // 100)                      # 10 ms windows
    n = len(samples) // win
    means = [0] * n
    for i in range(n):
        seg = samples[i * win:(i + 1) * win]
        means[i] = sum(v if v >= 0 else -v for v in seg) // win
    thr = max(160, int(max(means) * 0.04))
    first = next((i for i, m in enumerate(means) if m > thr), None)
    if first is None:
        return None
    last = n - 1 - next(i for i, m in enumerate(reversed(means)) if m > thr)
    pauses, run = [], 0
    for i in range(first, last + 1):
        if means[i] <= thr:
            run += 1
        else:
            if run >= 12:                          # >=120 ms of silence
                pauses.append([round((i - run) * .01, 3), round(i * .01, 3)])
            run = 0
    timing = {"dur": round(len(samples) / rate, 3),
              "lead": round(first * .01, 3),
              "tail": round((n - 1 - last) * .01, 3),
              "pauses": pauses}
    with _timing_lock:
        _timing_cache[key] = timing
        while len(_timing_cache) > 600:
            _timing_cache.popitem(last=False)
    return timing


def tts_cached(text, voice, model):
    key = tts_key(text, voice, model)
    with _tts_lock:
        wav = _tts_mem.get(key)
    if wav:
        return wav
    disk = CFG["cache_dir"] / f"{key}.wav"
    try:
        wav = disk.read_bytes()
        with _tts_lock:
            _tts_mem[key] = wav
        return wav
    except OSError:
        pass
    # collapse concurrent requests for the same chunk (e.g. warm + client)
    with _tts_lock:
        ev = _tts_inflight.get(key)
        if ev is None:
            _tts_inflight[key] = threading.Event()
    if ev is not None:
        ev.wait(timeout=150)
        with _tts_lock:
            wav = _tts_mem.get(key)
        if wav:
            return wav
        raise TTSError("synthesis failed in concurrent request", status=502)
    try:
        wav = _synthesize(text, voice, model)
        with _tts_lock:
            _tts_mem[key] = wav
            if len(_tts_mem) > 400:
                for k in list(_tts_mem)[:100]:
                    _tts_mem.pop(k, None)
        try:
            CFG["cache_dir"].mkdir(parents=True, exist_ok=True)
            disk.write_bytes(wav)
        except OSError:
            pass
        return wav
    finally:
        with _tts_lock:
            _tts_inflight.pop(key, None).set()


# ------------------------------------------------------------------ http ----

_env_lock = threading.Lock()


def persist_env_var(name, value):
    """Write/replace one var in the .env next to this script (kept mode 600)."""
    path = SCRIPT_DIR / ".env"
    with _env_lock:
        try:
            lines = path.read_text().splitlines()
        except OSError:
            lines = []
        out, found = [], False
        for line in lines:
            if re.match(rf"\s*{name}\s*=", line):
                out.append(f"{name}={value}")
                found = True
            else:
                out.append(line)
        if not found:
            out.append(f"{name}={value}")
        path.write_text("\n".join(out) + "\n")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def sse_pack(data):
    return f"data: {data}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ClaudeSpeaker/1.0"

    def log_message(self, fmt, *args):
        pass

    @property
    def bus(self):
        return self.server.bus

    # -- auth (only if SPEAKER_TOKEN is set; localhost use needs none) --
    def _authed(self):
        token = CFG["token"]
        if not token:
            return True
        self._set_cookie = False
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {token}":
            return True
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if q.get("token", [""])[0] == token:
            self._set_cookie = True
            return True
        cookies = self.headers.get("Cookie", "")
        return f"speaker_token={token}" in cookies

    def _headers(self, status, ctype, length=None, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        if getattr(self, "_set_cookie", False):
            self.send_header("Set-Cookie",
                             f"speaker_token={CFG['token']}; Path=/; HttpOnly")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self._headers(status, "application/json", len(body))
        self.wfile.write(body)

    def _bytes(self, data, ctype, status=200, extra=None):
        self._headers(status, ctype, len(data), extra)
        self.wfile.write(data)

    def do_GET(self):
        if not self._authed():
            return self._json({"error": "unauthorized"}, 401)
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        q = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/":
                page = (SCRIPT_DIR / "index.html").read_bytes()
                return self._bytes(page, "text/html; charset=utf-8")
            if path == "/health":
                return self._json({
                    "ok": True, "key_set": bool(CFG["api_key"]),
                    "keys": {"gemini": bool(CFG["api_key"]),
                             "openai": bool(CFG["openai_key"])},
                    "model": CFG["model"], "voice": CFG["voice"],
                    "models": MODELS,
                    "files_watched": self.server.watcher.n_files,
                    "history": len(self.bus.history),
                })
            if path == "/latest":
                return self._json({"record": self.bus.latest()})
            if path == "/history":
                return self._json({"history": self.bus.light_history()})
            if path.startswith("/record/"):
                rec = self.bus.get(urllib.parse.unquote(path[len("/record/"):]))
                if not rec:
                    return self._json({"error": "not found"}, 404)
                return self._json({"record": rec})
            if path == "/projects":
                return self._json({"projects": list_projects()})
            if path == "/sessions":
                d = _safe_project_dir(q.get("dir", [""])[0])
                if not d:
                    return self._json({"error": "bad project"}, 400)
                return self._json({"dir": d.name, "sessions": list_sessions(d)})
            if path == "/session":
                d = _safe_project_dir(q.get("dir", [""])[0])
                stem = q.get("file", [""])[0]
                if not d or not _SAFE_NAME.match(stem or ""):
                    return self._json({"error": "bad session"}, 400)
                payload = parse_session(d, stem)
                if payload is None:
                    return self._json({"error": "not found"}, 404)
                for m in payload["messages"]:
                    if m.get("id") and m.get("items"):
                        self.bus.register_items(m["id"], m["items"])
                return self._json({"session": payload})
            if path == "/events":
                return self._sse()
            if path == "/favicon.ico":
                return self._bytes(b"", "image/x-icon")
            return self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self._json({"error": f"server error: {e}"}, 500)
            except Exception:
                pass

    def do_POST(self):
        if not self._authed():
            return self._json({"error": "unauthorized"}, 401)
        path = urllib.parse.urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json({"error": "bad request"}, 400)
        if path == "/config":
            return self._config(req)
        if path != "/tts":
            return self._json({"error": "not found"}, 404)
        model = req.get("model") or CFG["model"]
        info = model_info(model)
        if not info:
            return self._json({"error": f"unknown model {model!r}"}, 400)
        if not provider_key(info["provider"]):
            name = "OPENAI_API_KEY" if info["provider"] == "openai" \
                else "GEMINI_API_KEY"
            return self._json(
                {"error": f"{name} is not set — add it in ⚙ settings"}, 503)
        voice = req.get("voice") or CFG["voice"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,40}", voice):
            return self._json({"error": "invalid voice"}, 400)
        rec = self.bus.get(req.get("rid") or "")
        if not rec:
            return self._json({"error": "unknown response id"}, 404)
        chunk = next((i for i in rec["items"]
                      if i["t"] == "chunk" and i["id"] == req.get("cid")), None)
        if not chunk:
            return self._json({"error": "unknown chunk id"}, 404)
        try:
            wav = tts_cached(chunk["text"], voice, model)
        except TTSError as e:
            return self._json({"error": str(e)}, e.status)
        except Exception as e:
            return self._json({"error": f"TTS failed: {e}"}, 502)
        extra = {"Cache-Control": "no-store"}
        try:
            timing = analyze_wav(tts_key(chunk["text"], voice, model), wav)
            if timing:
                extra["X-Timing"] = json.dumps(timing, separators=(",", ":"))
        except Exception:
            pass   # timing is best-effort; audio must still be served
        try:
            self._bytes(wav, "audio/wav", extra=extra)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _config(self, req):
        updates = []   # (env_name, cfg_key, value)
        gem = (req.get("api_key") or "").strip()
        oai = (req.get("openai_api_key") or "").strip()
        if gem:
            if not re.fullmatch(r"[A-Za-z0-9_.\-]{20,200}", gem):
                return self._json(
                    {"error": "that doesn't look like a Gemini API key"}, 400)
            updates.append(("GEMINI_API_KEY", "api_key", gem))
        if oai:
            if not re.fullmatch(r"[A-Za-z0-9_.\-]{20,300}", oai):
                return self._json(
                    {"error": "that doesn't look like an OpenAI API key"}, 400)
            updates.append(("OPENAI_API_KEY", "openai_key", oai))
        if not updates:
            return self._json({"error": "no key provided"}, 400)
        warning = ""
        for env_name, cfg_key, value in updates:
            CFG[cfg_key] = value
            try:
                persist_env_var(env_name, value)
                log(f"{env_name} updated via UI and saved to .env")
            except OSError as e:
                warning = f"key active but not saved to .env: {e}"
        resp = {"ok": True,
                "keys": {"gemini": bool(CFG["api_key"]),
                         "openai": bool(CFG["openai_key"])}}
        if warning:
            resp["warning"] = warning
        return self._json(resp)

    def _sse(self):
        q = self.bus.add_client()
        try:
            self._headers(200, "text/event-stream", extra={
                "Cache-Control": "no-cache",
                "Connection": "close",
                "X-Accel-Buffering": "no",
            })
            hello = json.dumps({"type": "hello", "record": self.bus.latest()})
            self.wfile.write(sse_pack(hello))
            self.wfile.flush()
            while True:
                try:
                    item = q.get(timeout=15)
                    self.wfile.write(sse_pack(item))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.bus.remove_client(q)


# ------------------------------------------------------------------ main ----

def log(msg):
    print(f"[speaker] {msg}", flush=True)


class QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exception()
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return   # client hung up — routine, not worth a traceback
        super().handle_error(request, client_address)


def main():
    if not CFG["claude_dir"].is_dir():
        log(f"WARNING: {CFG['claude_dir']} does not exist yet — will watch for it")
    bus = Bus()
    watcher = Watcher(bus)
    watcher.start()
    try:
        httpd = QuietHTTPServer((CFG["host"], CFG["port"]), Handler)
    except OSError as e:
        log(f"cannot bind {CFG['host']}:{CFG['port']}: {e}")
        log("is another instance already running (e.g. under supervisor)?")
        sys.exit(1)
    httpd.bus = bus
    httpd.watcher = watcher

    log(f"Claude Speaker on http://{CFG['host']}:{CFG['port']}  "
        f"(model={CFG['model']}, voice={CFG['voice']})")
    if not CFG["api_key"]:
        log("NOTE: GEMINI_API_KEY not set — page will load but TTS is disabled. "
            f"Put it in {SCRIPT_DIR / '.env'}")
    ssh_port = os.environ.get("VAST_TCP_PORT_22")
    ip = os.environ.get("PUBLIC_IPADDR")
    if ssh_port and ip:
        log("to listen from your laptop:  "
            f"ssh -p {ssh_port} -L {CFG['port']}:127.0.0.1:{CFG['port']} root@{ip}")
        log(f"then open http://localhost:{CFG['port']}  "
            "(VS Code / Cursor remote SSH auto-forwards the port too)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("bye")


if __name__ == "__main__":
    main()
