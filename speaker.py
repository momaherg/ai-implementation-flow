#!/usr/bin/env python3
"""Claude Speaker — listen to your latest Claude Code response.

Watches ~/.claude/projects/**/*.jsonl (all projects, all sessions), extracts the
final assistant text of each turn, and serves a tiny web app that reads it aloud
via Gemini TTS with a word-level cursor.

Pure Python stdlib — no dependencies. Run: python3 speaker.py
"""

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
    "voice": os.environ.get("SPEAKER_VOICE", "Kore"),
    "api_key": os.environ.get("GEMINI_API_KEY", ""),
    "token": os.environ.get("SPEAKER_TOKEN", ""),
    "warm": os.environ.get("SPEAKER_WARM", "1").lower() not in ("0", "false", ""),
    "pcm_rate": int(os.environ.get("SPEAKER_PCM_RATE", "24000")),
    "api_revision": os.environ.get("SPEAKER_API_REVISION", "2026-05-20"),
    "style": os.environ.get("SPEAKER_STYLE", ""),
    "cache_dir": Path(os.environ.get(
        "SPEAKER_CACHE", str(Path.home() / ".cache" / "claude-speaker"))),
}

FIRST_CHUNK_CHARS = 200   # small first chunk => fast time-to-first-audio
CHUNK_CHARS = 450
HARD_SENTENCE_CAP = 700
HISTORY_MAX = 50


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


def _block_units(block):
    """Split a prose block into (style, text) units: paragraphs, headings, bullets."""
    units, cur = [], []

    def flush():
        if cur:
            units.append(("p", " ".join(cur)))
            cur.clear()

    for line in block.split("\n"):
        s = re.sub(r"^>\s?", "", line.strip())
        if not s:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", s)
        if m:
            flush()
            units.append(("h", m.group(2)))
            continue
        m = re.match(r"^([-*+]|\d{1,3}[.)])\s+(.*)", s)
        if m:
            flush()
            units.append(("li", m.group(2)))
            continue
        if re.match(r"^[|\s:\-–—]+$", s):   # table separators, horizontal rules
            continue
        if s.startswith("|"):
            flush()
            cells = [c.strip() for c in s.strip("|").split("|") if c.strip()]
            if cells:
                units.append(("li", ", ".join(cells)))
            continue
        cur.append(s)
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
            for style, unit_text in _block_units(block):
                unit_text = _strip_inline_md(unit_text).strip()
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


# ------------------------------------------------------------------- bus ----

class Bus:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = []          # oldest -> newest, records with items
        self.clients = []          # SSE client queues
        self.started = time.time()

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
            clients = list(self.clients)
        if live:
            event = {"type": "response", "update": updated, "record": record}
            data = json.dumps(event)
            for q in clients:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass
            if clients and CFG["warm"] and CFG["api_key"]:
                threading.Thread(target=self._warm, args=(record,),
                                 daemon=True).start()

    def _warm(self, record):
        first = next((i for i in record["items"] if i["t"] == "chunk"), None)
        if first:
            try:
                tts_cached(first["text"], CFG["voice"])
            except Exception as e:
                log(f"warm-synthesis failed: {e}")

    def latest(self):
        with self.lock:
            return self.history[-1] if self.history else None

    def get(self, rid):
        with self.lock:
            for r in self.history:
                if r["id"] == rid:
                    return r
        return None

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


def _find_audio_b64(obj):
    """Locate base64 audio in the API response, tolerating layout variants."""
    try:
        return obj["output_audio"]["data"]
    except (KeyError, TypeError):
        pass
    try:
        return obj["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    except (KeyError, IndexError, TypeError):
        pass
    best = [None]

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "data" and isinstance(v, str) and len(v) > 1000:
                    if best[0] is None or len(v) > len(best[0]):
                        best[0] = v
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    return best[0]


def _gemini_call(text, voice):
    model = CFG["model"]
    if CFG["style"]:
        text = CFG["style"].rstrip() + " " + text
    if "2.5" in model:
        # legacy generateContent-style TTS API
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{model}:generateContent")
        body = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        }
    else:
        url = "https://generativelanguage.googleapis.com/v1beta/interactions"
        body = {
            "model": model,
            "input": text,
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": voice}]},
        }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json",
        "x-goog-api-key": CFG["api_key"],
        "Api-Revision": CFG["api_revision"],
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
    b64 = _find_audio_b64(payload)
    if not b64:
        raise TTSError("no audio in Gemini response: "
                       + json.dumps(payload)[:300], status=502)
    return _pcm_to_wav(base64.b64decode(b64), CFG["pcm_rate"])


def tts_cached(text, voice):
    key = hashlib.sha256(
        f"{CFG['model']}|{voice}|{CFG['style']}|{text}".encode()).hexdigest()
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
        wav = _gemini_call(text, voice)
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
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/":
                page = (SCRIPT_DIR / "index.html").read_bytes()
                return self._bytes(page, "text/html; charset=utf-8")
            if path == "/health":
                return self._json({
                    "ok": True, "key_set": bool(CFG["api_key"]),
                    "model": CFG["model"], "voice": CFG["voice"],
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
        if not CFG["api_key"]:
            return self._json(
                {"error": "GEMINI_API_KEY is not set — add it to "
                          f"{SCRIPT_DIR / '.env'} and restart"}, 503)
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
            wav = tts_cached(chunk["text"], voice)
        except TTSError as e:
            return self._json({"error": str(e)}, e.status)
        except Exception as e:
            return self._json({"error": f"TTS failed: {e}"}, 502)
        try:
            self._bytes(wav, "audio/wav", extra={"Cache-Control": "no-store"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _config(self, req):
        key = (req.get("api_key") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.\-]{20,200}", key):
            return self._json({"error": "that doesn't look like an API key"}, 400)
        CFG["api_key"] = key
        try:
            persist_env_var("GEMINI_API_KEY", key)
        except OSError as e:
            return self._json({"ok": True, "key_set": True, "persisted": False,
                               "warning": f"key active but not saved to .env: {e}"})
        log("GEMINI_API_KEY updated via UI and saved to .env")
        return self._json({"ok": True, "key_set": True, "persisted": True})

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


def main():
    if not CFG["claude_dir"].is_dir():
        log(f"WARNING: {CFG['claude_dir']} does not exist yet — will watch for it")
    bus = Bus()
    watcher = Watcher(bus)
    watcher.start()
    try:
        httpd = ThreadingHTTPServer((CFG["host"], CFG["port"]), Handler)
    except OSError as e:
        log(f"cannot bind {CFG['host']}:{CFG['port']}: {e}")
        log("is another instance already running (e.g. under supervisor)?")
        sys.exit(1)
    httpd.daemon_threads = True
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
