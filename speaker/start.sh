#!/usr/bin/env bash
# Claude Speaker — one-command start on any machine (stdlib only, no deps).
set -e
cd "$(dirname "$0")"
exec python3 speaker.py
