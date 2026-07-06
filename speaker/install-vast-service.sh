#!/usr/bin/env bash
# Install Claude Speaker as an always-on supervisor service on a Vast.ai instance.
# Idempotent — safe to re-run after pulling updates or moving the repo.
set -e
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

cat > /opt/supervisor-scripts/speaker.sh <<EOF
#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "\${utils}/logging.sh" 2>/dev/null || true
. "\${utils}/environment.sh" 2>/dev/null || true
exec python3 "${REPO_DIR}/speaker.py" 2>&1
EOF
chmod +x /opt/supervisor-scripts/speaker.sh

cat > /etc/supervisor/conf.d/speaker.conf <<'EOF'
[program:speaker]
environment=PROC_NAME="%(program_name)s",PYTHONUNBUFFERED=1
command=/opt/supervisor-scripts/speaker.sh
autostart=true
autorestart=unexpected
stdout_logfile=/dev/stdout
redirect_stderr=true
stdout_logfile_maxbytes=0
EOF

supervisorctl reread
supervisorctl update
supervisorctl restart speaker 2>/dev/null || supervisorctl start speaker || true
sleep 1
supervisorctl status speaker

PORT="${SPEAKER_PORT:-8484}"
echo
echo "Claude Speaker is running on 127.0.0.1:${PORT} (logs: /var/log/portal/speaker.log)"
if [ -n "${VAST_TCP_PORT_22}" ] && [ -n "${PUBLIC_IPADDR}" ]; then
  echo "Listen from your laptop:"
  echo "  ssh -p ${VAST_TCP_PORT_22} -L ${PORT}:127.0.0.1:${PORT} root@${PUBLIC_IPADDR}"
  echo "  then open http://localhost:${PORT}"
  echo "(VS Code / Cursor remote-SSH forwards the port automatically.)"
fi
