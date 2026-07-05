# 🔊 Claude Speaker

Listen to your latest Claude Code response, read aloud by Gemini TTS, with a
word-level cursor tracking the audio through the text.

No `/copy`, no steps: a watcher tails `~/.claude/projects/**/*.jsonl` — the
transcripts Claude Code writes for **every project and session** — and pushes
each finished assistant response to an always-open browser tab. Turn on
**autoplay** and new responses simply start speaking; or press **space** / click
any sentence to start from there.

- **Fast**: the first sentence is synthesized as a small chunk (one short API
  call), the next chunk pre-fetches while the current one plays, and all audio
  is cached in memory + `~/.cache/claude-speaker`. Replays are instant.
- **Generic**: not tied to a project or session — it always shows the newest
  response across the whole machine, with a history drawer for the last 50.
- **Zero dependencies**: one Python stdlib file. Clone → run.

## Quick start (any machine)

```bash
git clone <this-repo> speaker && cd speaker
cp .env.example .env        # put your GEMINI_API_KEY in it (aistudio.google.com)
./start.sh
```

## Hearing it over SSH

Audio plays in **your local browser** — the remote box only serves the page and
WAV bytes, so it needs no sound device. Two ways in:

1. **VS Code / Cursor remote-SSH**: nothing to do — the editor auto-forwards
   port 8484 when the server starts. Open <http://localhost:8484> locally.
2. **Plain SSH**: add a forward to your ssh command (or `~/.ssh/config`):

   ```bash
   ssh -p <ssh-port> -L 8484:127.0.0.1:8484 root@<host>
   # then open http://localhost:8484 on your laptop
   ```

   In `~/.ssh/config`, `LocalForward 8484 127.0.0.1:8484` makes it automatic.

The server binds `127.0.0.1` on purpose: nothing is exposed publicly and no
token is needed. If you ever put it on a public port/tunnel, set
`SPEAKER_TOKEN` in `.env` and open the page as `http://…/?token=<value>` once
(it then sticks via cookie).

## Vast.ai: run it as an always-on service

```bash
./install-vast-service.sh
```

This registers it with supervisor so it survives crashes and reboots and starts
the moment the instance boots — clone the repo on a new box, run the installer
once, done. Logs land in `/var/log/portal/speaker.log`.

## Configuration

All via `.env` next to `speaker.py` (see `.env.example`). Notable:

| var | default | |
|---|---|---|
| `GEMINI_API_KEY` | — | required for audio |
| `SPEAKER_TTS_MODEL` | `gemini-3.1-flash-tts-preview` | any Gemini TTS model; names containing `2.5` automatically use the older `generateContent` API shape |
| `SPEAKER_VOICE` | `Kore` | default voice (page has a live dropdown) |
| `SPEAKER_PORT` | `8484` | |
| `SPEAKER_WARM` | `1` | pre-synthesize the first sentence of every new response while a tab is connected, so pressing play (or autoplay) is near-instant |
| `SPEAKER_STYLE` | empty | style instruction prepended to TTS input, e.g. `Read briskly and clearly:` |

## How it decides what to read

Claude Code appends one JSONL line per API message. Messages that contain a
`tool_use` block are interim narration ("Let me check that file…") and are
skipped; a **text-only assistant message** is the response you actually read at
the end of a turn, and that's what gets published. Subagent sidechains and
synthetic error messages are ignored. Markdown is lightly stripped for speech;
fenced code blocks are shown dimmed but not spoken.

## UI cheatsheet

| key | action |
|---|---|
| `space` | play / pause |
| `← / →` | previous / next sentence |
| click a sentence | play from there |
| autoplay toggle | speak every new response as it arrives |
