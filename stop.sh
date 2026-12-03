#!/usr/bin/env bash
# Stop CooPulseIQ_AI (PulseIQ8_AI).
#   ./stop.sh          stop the API (Ollama keeps running, so models stay loaded for the next start)
#   ./stop.sh --all    also stop Ollama (the Docker container pulseiq8-ollama, or the Ollama Mac app)
# Never stops Docker Desktop itself.
set -uo pipefail
cd "$(dirname "$0")"
PORT="$(grep -E '^PORT=' .env 2>/dev/null | tail -1 | cut -d= -f2 | tr -d '"')"; PORT="${PORT:-8091}"
PIDF=logs/coopulseiq-ai.pid
port_pids() {
  for p in $(lsof -ti tcp:"$1" -sTCP:LISTEN 2>/dev/null); do
    case "$(ps -p "$p" -o comm= 2>/dev/null)" in
      *com.docker*|*docker*|*vpnkit*|*Docker*) ;;
      *) echo "$p" ;;
    esac
  done
}

# the API started by ./start.sh (./run.sh → uvicorn)
PIDS=""
[ -f "$PIDF" ] && PIDS="$(cat "$PIDF")"
[ -f logs/pulseiq.pid ] && PIDS="$PIDS $(cat logs/pulseiq.pid)"     # started by an older start.sh
PIDS="$PIDS $(port_pids "$PORT")"
PIDS="$(echo $PIDS | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -u | tr '\n' ' ')"
if [ -n "${PIDS// /}" ]; then
  kill $PIDS 2>/dev/null; sleep 2
  for p in $PIDS; do kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null; done
  echo "✓ CooPulseIQ_AI stopped (port $PORT)"
else
  echo "· CooPulseIQ_AI (./run.sh) was not running"
fi
rm -f "$PIDF" logs/pulseiq.pid

# the API as a Docker container: stop the container only
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^pulseiq8-ai$'; then
  docker compose stop pulseiq8-ai >/dev/null && echo "✓ CooPulseIQ_AI container stopped"
fi

if [ "${1:-}" = "--all" ]; then
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^pulseiq8-ollama$'; then
    docker compose --profile ollama stop ollama >/dev/null && echo "✓ Ollama (Docker) stopped — models kept in the volume"
  elif pgrep -xq Ollama 2>/dev/null; then
    osascript -e 'quit app "Ollama"' && echo "✓ Ollama app quit"
  else
    echo "· Ollama was not running"
  fi
fi
