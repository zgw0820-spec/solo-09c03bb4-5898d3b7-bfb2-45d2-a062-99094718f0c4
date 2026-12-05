#!/usr/bin/env bash
# Run the SAME five-process topology as docker-compose.yml without Docker:
#   worker-a  on 127.0.0.1:8001 (WORKER_SIDE=A, built-in NumPy samples)
#   worker-b  on 127.0.0.1:8002 (WORKER_SIDE=B)
#   api       on 127.0.0.1:8000 (WORKER_MODE=http -> the two workers;
#                                also hosts the /api/package/build 制包 API)
#   station-a on 127.0.0.1:8011 (offline 工位 A: /station/install|predict)
#   station-b on 127.0.0.1:8012 (offline 工位 B)
#
# Station models persist under ${STATION_DATA_ROOT:-/tmp/reg-station-data}/<a|b>
# (set STATION_DATA_ROOT to a workspace dir to keep state across reboots).
#
# Use PYTHON=/path/to/venv/bin/python if dependencies live in a virtualenv.
# Logs go to /tmp/reg-train-logs/.  Ctrl-C stops all five processes.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-/tmp/reg-train-logs}"
STATION_DATA_ROOT="${STATION_DATA_ROOT:-/tmp/reg-station-data}"
mkdir -p "$LOG_DIR" "$STATION_DATA_ROOT/a" "$STATION_DATA_ROOT/b"
cd "$ROOT"

if ! "$PY" -c "import fastapi, uvicorn, numpy" 2>/dev/null; then
  echo "Missing dependencies for $PY. Install with:  $PY -m pip install -r requirements.txt"
  exit 1
fi

PIDS=()
cleanup() {
  echo
  echo "Stopping local topology..."
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting worker A on http://127.0.0.1:8001 ..."
WORKER_SIDE=A "$PY" -m uvicorn app.worker_main:app --host 127.0.0.1 --port 8001 \
  >"$LOG_DIR/worker-a.log" 2>&1 &
PIDS+=("$!")

echo "Starting worker B on http://127.0.0.1:8002 ..."
WORKER_SIDE=B "$PY" -m uvicorn app.worker_main:app --host 127.0.0.1 --port 8002 \
  >"$LOG_DIR/worker-b.log" 2>&1 &
PIDS+=("$!")

echo "Starting API on http://127.0.0.1:8000 ..."
WORKER_MODE=http \
  WORKER_A_URL=http://127.0.0.1:8001 \
  WORKER_B_URL=http://127.0.0.1:8002 \
  "$PY" -m uvicorn app.api_main:app --host 127.0.0.1 --port 8000 \
  >"$LOG_DIR/api.log" 2>&1 &
PIDS+=("$!")

echo "Starting station A on http://127.0.0.1:8011 (data: $STATION_DATA_ROOT/a) ..."
STATION_ID=A STATION_DATA_DIR="$STATION_DATA_ROOT/a" \
  "$PY" -m uvicorn app.station_main:app --host 127.0.0.1 --port 8011 \
  >"$LOG_DIR/station-a.log" 2>&1 &
PIDS+=("$!")

echo "Starting station B on http://127.0.0.1:8012 (data: $STATION_DATA_ROOT/b) ..."
STATION_ID=B STATION_DATA_DIR="$STATION_DATA_ROOT/b" \
  "$PY" -m uvicorn app.station_main:app --host 127.0.0.1 --port 8012 \
  >"$LOG_DIR/station-b.log" 2>&1 &
PIDS+=("$!")

# Wait for the API health endpoint (uvicorn startup is quick).
for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

if ! curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
  echo "API did not become healthy; last api log:"
  tail -40 "$LOG_DIR/api.log" || true
  exit 1
fi

for spec in "station-a http://127.0.0.1:8011" "station-b http://127.0.0.1:8012"; do
  name="${spec%% *}"; base="${spec##* }"
  ok=0
  for _ in $(seq 1 60); do
    if curl -fsS "$base/health" >/dev/null 2>&1; then ok=1; break; fi
    sleep 0.5
  done
  if [ "$ok" != 1 ]; then
    echo "$name did not become healthy; last log:"
    tail -40 "$LOG_DIR/$name.log" || true
    exit 1
  fi
done

cat <<EOF

Topology is up:
  API + dashboard : http://127.0.0.1:8000/   (dashboard at /ui/; 制包 /api/package/build)
  worker A health : http://127.0.0.1:8001/health
  worker B health : http://127.0.0.1:8002/health
  station A       : http://127.0.0.1:8011  (/station/state|install|predict)
  station B       : http://127.0.0.1:8012
  station data    : $STATION_DATA_ROOT/{a,b}  (persists across restarts)
  logs            : $LOG_DIR/{api,worker-a,worker-b,station-a,station-b}.log

Try:
  ./examples/requests.sh            # trial platform APIs
  ./examples/package_requests.sh    # 制包 -> 携带 -> A/B 安装 -> 预测 全流程
  python scripts/package_selftest.py --live \\
      --api-url http://127.0.0.1:8000 \\
      --station-a-url http://127.0.0.1:8011 \\
      --station-b-url http://127.0.0.1:8012
Press Ctrl-C to stop all processes.
EOF

wait
