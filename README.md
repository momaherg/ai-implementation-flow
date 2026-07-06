# AI Implementation Flow

Tools for staying in the flow while an AI coding agent does the implementation.

When you work with agents like Claude Code, the bottleneck shifts: the agent
writes the code, and *your* job becomes following its reasoning, reviewing its
plans, and steering. These tools make that side of the loop faster and more
pleasant — starting with your ears, later your eyes.

## Components

### 🔊 [`speaker/`](speaker/) — listen to your coding agent

A zero-dependency web app that watches Claude Code's transcripts (every
project, every session on the machine) and reads responses aloud with Gemini
TTS the moment they finish — no copy-pasting, no exporting.

- **Live mode**: keep a tab open; with autoplay on, each new response starts
  speaking as soon as the agent finishes writing it.
- **Browse mode**: explore all projects → sessions → the full back-and-forth
  of any conversation (your prompts, the agent's replies, tool-call activity),
  and play any message from any sentence.
- **Reading cursor**: a word-level marker tracks the audio through the text,
  synced against measured pauses in the synthesized audio. Sentences show two
  progress indications — what you've heard and what's already synthesized.
- **Streaming**: playback starts after one short TTS call for the first
  sentence while the rest loads in parallel; everything is cached, replays
  are instant. Markdown renders properly — including tables, spoken row by
  row with their column names.

→ setup and docs in [`speaker/README.md`](speaker/README.md)

### 👁 visual aids — *coming*

Visual companions for following an implementation as it happens: what the
agent is touching, how the pieces connect, and where the work is going.

## Requirements at a glance

- Claude Code writing transcripts locally (`~/.claude/projects/…` — the default)
- Python 3.10+ (stdlib only, nothing to install)
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com)
  for the TTS

## License

[MIT](LICENSE)
