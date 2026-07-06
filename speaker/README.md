# 🔊 Claude Speaker

Listen to your latest Claude Code response, read aloud by Gemini TTS, with a
word-level cursor tracking the audio through the text.

No `/copy`, no steps: a watcher tails `~/.claude/projects/**/*.jsonl` — the
transcripts Claude Code writes for **every project and session** — and pushes
each finished assistant response to an always-open browser tab. Turn on
**autoplay** and new responses simply start speaking; or press **space** / click
any sentence to start from there.

- **Fast**: the first sentence is synthesized as a small chunk (one short API
  call) and playback starts immediately while the rest of the message streams
  in (2 parallel synth requests). All audio is cached in memory +
  `~/.cache/claude-speaker`; replays are instant.
- **Two progress layers**: the footer bar and the text itself show what you've
  *read* (orange fill / dimmed sentences) and what's *loaded* (green underline
  / green bar) — like a video buffer. Stopping the loading and pausing the
  audio are separate controls.
- **Browse everything**: the sidebar lists every project on the machine, its
  sessions (titled by their summary or first prompt), and the full back-and-forth
  of any session — your prompts, Claude's replies, and tool-call runs between
  them. Press ▶ on any message, or click any sentence, to listen from there.
- **Zero dependencies**: one Python stdlib file. Clone → run.

## Quick start (any machine)

```bash
git clone https://github.com/momaherg/ai-implementation-flow.git
cd ai-implementation-flow/speaker
./start.sh                  # then set your Gemini API key from the page (⚙)
```

(Or put the key in a `.env` file first: `cp .env.example .env` and edit —
get a free key at [aistudio.google.com](https://aistudio.google.com).)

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
| `GEMINI_API_KEY` | — | for the Gemini TTS models (also settable from the ⚙ dialog) |
| `OPENAI_API_KEY` | — | for GPT-4o mini TTS / tts-1 / tts-1-hd (also settable from ⚙) |
| `SPEAKER_TTS_MODEL` | `gemini-3.1-flash-tts-preview` | default model; the header dropdown lists all supported models **with approximate prices** (edit the `MODELS` table in `speaker.py` as pricing changes) |
| `SPEAKER_VOICE` | `Zephyr` | default voice (per-provider voice dropdown in the page) |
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

| control | action |
|---|---|
| `space` / ▶ | play / pause the **audio** (loading keeps going) |
| `✕ stop loading` chip | cancel background synthesis (audio keeps playing; `⟳ load all` resumes it) |
| ⏹ | stop audio **and** loading |
| `← / →` | previous / next sentence |
| click a sentence | play that message from there |
| click the progress bar | jump within the current message |
| autoplay toggle | speak every new response as it arrives (Live view) |
