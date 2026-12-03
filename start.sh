#!/usr/bin/env bash
# Start CooPulseIQ_AI (PulseIQ8_AI) in the background: Ollama for the local models + the API on PORT (.env, default 8091).
#   ./start.sh            start: Ollama (already running / Ollama Mac app / Docker) + the API (./run.sh, log in logs/)
#   ./start.sh --app      use the Ollama Mac app (GPU, much faster on a Mac) — never Ollama in Docker
#   ./start.sh --cloud    no Ollama: only cloud models answer (Amazon Bedrock / Claude / OpenAI / Gemini keys in .env)
#   ./start.sh --docker   run the API in Docker too (docker compose, container pulseiq8-ai)
# Stop with ./stop.sh   ·   log: tail -f logs/coopulseiq-ai.log
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-}"
[ -f .env ] || { cp .env.example .env; echo "· created .env from .env.example — set PULSEIQ8_AI_KEYS in it"; }
# a setting from .env (last non-empty line, "export X=…" allowed), else from this shell's environment
env_get() {
  local v
  v="$(grep -E "^(export +)?$1=" .env 2>/dev/null | sed -E "s/^(export +)?$1=//" | tr -d "\"'" | sed -E 's/[[:space:]]+$//' | grep -v '^$' | tail -1 || true)"
  [ -n "$v" ] && { echo "$v"; return; }
  printenv "$1" || true
}
PORT="$(env_get PORT)"; PORT="${PORT:-8091}"
OLLAMA_URL="http://localhost:11434"
LOG=logs/coopulseiq-ai.log; PIDF=logs/coopulseiq-ai.pid
mkdir -p logs

# PIDs listening on a port, except Docker Desktop's own processes (it holds the ports of running containers:
# killing it would stop Docker for everything)
port_pids() {
  for p in $(lsof -ti tcp:"$1" -sTCP:LISTEN 2>/dev/null); do
    case "$(ps -p "$p" -o comm= 2>/dev/null)" in
      *com.docker*|*docker*|*vpnkit*|*Docker*) ;;
      *) echo "$p" ;;
    esac
  done
}
ollama_up() { curl -fsS -m 2 "$OLLAMA_URL/api/tags" >/dev/null 2>&1; }
docker_ok() { command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; }

# a cloud model is configured? (then a missing Ollama is not fatal)
HAS_CLOUD=""
for k in AWS_BEARER_TOKEN_BEDROCK ANTHROPIC_API_KEY OPENAI_API_KEY GEMINI_API_KEY; do [ -n "$(env_get $k)" ] && HAS_CLOUD="$k"; done
[ "$(env_get BEDROCK_USE_IAM)" = "true" ] && HAS_CLOUD="BEDROCK_USE_IAM"

# PULSEIQ8_PROVIDERS without "ollama" (e.g. bedrock): no local models at all — never start / wait for Ollama
ONLY="$(env_get PULSEIQ8_PROVIDERS | tr -d ' ')"
if [ -n "$ONLY" ] && [[ ",$ONLY," != *",ollama,"* ]]; then
  [ "$MODE" = "--app" ] && echo "! --app ignored: PULSEIQ8_PROVIDERS=$ONLY (no local models)"
  MODE_OLLAMA=skip
  if [[ ",$ONLY," == *",bedrock,"* ]]; then
    if [ "$(env_get BEDROCK_USE_IAM)" = "true" ]; then
      # access key in .env, or an AWS profile / SSO on this Mac (~/.aws)
      if [ -z "$(env_get AWS_ACCESS_KEY_ID)" ] || [ -z "$(env_get AWS_SECRET_ACCESS_KEY)" ]; then
        if [ -z "$(env_get AWS_PROFILE)" ] && [ ! -f "$HOME/.aws/credentials" ] && [ ! -f "$HOME/.aws/config" ]; then
          echo "✗ Amazon Bedrock with IAM: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY are empty in $(pwd)/.env"
          echo "  open it (e.g. open -e .env), fill both lines (no spaces around =), save, run ./start.sh again"; exit 1
        fi
        echo "· AWS credentials from ${AWS_PROFILE:-the default profile in ~/.aws}"
      fi
    elif [ -z "$(env_get AWS_BEARER_TOKEN_BEDROCK)" ]; then
      echo "✗ Amazon Bedrock only (PULSEIQ8_PROVIDERS=$ONLY) but no credentials in .env:"
      echo "  AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY with BEDROCK_USE_IAM=true, or a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK"; exit 1
    fi
  fi
  echo "· providers: $ONLY only — Ollama not used (region $(env_get AWS_REGION), model $(env_get BEDROCK_GENERAL_MODEL))"
fi

# ---------------------------------------------------------------- 1) Ollama (local models)
if [ "${MODE_OLLAMA:-}" = "skip" ]; then
  :
elif [ "$MODE" = "--cloud" ]; then
  [ -n "$HAS_CLOUD" ] || { echo "✗ --cloud but no cloud key in .env (AWS_BEARER_TOKEN_BEDROCK, ANTHROPIC_API_KEY …)"; exit 1; }
  echo "· skipping Ollama (--cloud): only cloud models will answer"
else
  if ollama_up; then
    echo "✓ Ollama already running on 11434"
  elif [ "$MODE" != "--app" ] && [ -d /Applications/Ollama.app ]; then
    echo "… starting the Ollama app (GPU)"; open -a Ollama
  elif [ "$MODE" = "--app" ]; then
    [ -d /Applications/Ollama.app ] || { echo "✗ --app but the Ollama app is not installed (https://ollama.com/download)"; exit 1; }
    echo "… starting the Ollama app (GPU)"; open -a Ollama
  elif docker_ok; then
    echo "… starting Ollama in Docker (pulseiq8-ollama) — the first start downloads OLLAMA_MODELS"
    DOCKER_OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up -d ollama ollama-pull
  elif [ -n "$HAS_CLOUD" ]; then
    echo "! no Ollama (install the Ollama app or start Docker Desktop): only cloud models will answer"
  else
    echo "✗ no Ollama: install the Ollama app (https://ollama.com/download) or start Docker Desktop"; exit 1
  fi
  for _ in $(seq 1 60); do ollama_up && break; sleep 1; done
  if ollama_up; then
    MODELS="$(curl -fsS "$OLLAMA_URL/api/tags" | python3 -c 'import sys,json; print(" ".join(m["name"] for m in json.load(sys.stdin)["models"]))' 2>/dev/null || true)"
    echo "  models: ${MODELS:-none yet}"
    # the general tier's first model answers most chats: make sure it is there
    WANT="$(env_get GENERAL_MODEL)"; WANT="${WANT:-qwen3:8b}"
    case " $MODELS " in
      *" $WANT "*) echo "✓ $WANT is installed" ;;
      *) if command -v ollama >/dev/null; then echo "… pulling $WANT (first time only)"; ollama pull "$WANT" || echo "! pull failed — run: ollama pull $WANT"
         elif docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^pulseiq8-ollama$'; then
           echo "… pulling $WANT in Docker (first time only)"; docker exec pulseiq8-ollama ollama pull "$WANT" || true
         else echo "! $WANT is not installed — run: ollama pull $WANT"; fi ;;
    esac
  elif [ -n "$HAS_CLOUD" ]; then
    echo "! Ollama did not answer on 11434: only cloud models will answer"
  else
    echo "✗ Ollama did not answer on 11434"; exit 1
  fi
fi

# ---------------------------------------------------------------- 2) the API
if [ "$MODE" = "--docker" ]; then
  docker_ok || { echo "✗ --docker but Docker is not running"; exit 1; }
  echo "… starting the API in Docker (pulseiq8-ai) on port $PORT"
  docker compose up -d --build pulseiq8-ai
else
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "✓ CooPulseIQ_AI already running (pid $(cat "$PIDF")) on http://localhost:$PORT"; exit 0
  fi
  # a container on the same port (pulseiq8-ai, or another) would answer instead of this server: stop it — never Docker
  for c in $( { docker ps --format '{{.Names}}' 2>/dev/null | grep '^pulseiq8-ai$'; docker ps --filter "publish=$PORT" --format '{{.Names}}' 2>/dev/null; } | sort -u); do
    echo "… stopping Docker container $c (it uses port $PORT)"; docker stop "$c" >/dev/null || true
  done
  OLD="$(port_pids "$PORT" | tr '\n' ' ')"
  if [ -n "${OLD// /}" ]; then echo "… port $PORT busy (pid $OLD) — stopping it"; kill $OLD 2>/dev/null || true; sleep 2; fi
  echo "… starting CooPulseIQ_AI on port $PORT (log: $LOG)"
  # own session: Ctrl+C or closing this Terminal must not stop the server
  nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' ./run.sh >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
fi

for _ in $(seq 1 120); do
  if curl -fsS -m 2 "http://localhost:$PORT/health" >/dev/null 2>&1; then
    echo "✓ CooPulseIQ_AI up:  chat http://localhost:$PORT/   ·   API http://localhost:$PORT/v1   ·   stop: ./stop.sh"
    exit 0
  fi
  if [ "$MODE" != "--docker" ] && ! kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "✗ CooPulseIQ_AI exited — last log lines:"; tail -20 "$LOG"; exit 1
  fi
  sleep 1
done
echo "✗ no answer on http://localhost:$PORT/health after 120 s — see ${MODE:+docker compose logs pulseiq8-ai / }$LOG"; exit 1
