#!/usr/bin/env bash
# Keep a config running until every call has succeeded: restarts the vLLM server and the
# harness whenever the server dies or hangs, then writes results/results_<config>.md.
# Start it detached so it survives the editor/Claude session closing:
#   setsid nohup scripts/run_until_done.sh harness/configs/A.yaml \
#       openai/gpt-oss-120b gpt-oss-120b > results/logs/watchdog.log 2>&1 < /dev/null &
set -uo pipefail
CFG=${1:?config yaml}; MODEL=${2:?hf model id}; NAME=${3:?served name}
PORT=8000; GPUS=0,1; MAX_LEN=65536
cd "$(dirname "$0")/.."
CONFIG=$(small_judges/bin/python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")
LOGS=results/logs; mkdir -p "$LOGS"
export GPU_UTIL=0.97   # (--disable-custom-all-reduce left no room for a 65k request, 2026-11-15)

healthy() { curl -s -m 10 "localhost:$PORT/health" >/dev/null; }
# a hung engine still answers /health for ~15 min; also require a tiny completion to return
answers() { curl -s -m 120 "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$NAME\",\"prompt\":\"hi\",\"max_tokens\":1}" | grep -q choices; }
log() { echo "[$(date '+%F %T')] $*"; }

start_server() {
    pkill -f "vllm serve" ; sleep 20; pkill -9 -f "vllm serve"; sleep 5
    log "starting server"
    scripts/serve_vllm.sh "$MODEL" "$NAME" $PORT $GPUS $MAX_LEN >> "$LOGS/vllm_$NAME.log" 2>&1 &
    for _ in $(seq 120); do healthy && answers && { log "server ready"; return 0; }; sleep 15; done
    log "server did not come up"; return 1
}

remaining() {
    small_judges/bin/python harness/run.py --config "$CFG" --dry-run | grep -oE '[0-9]+ to run' | grep -oE '[0-9]+'
}

for attempt in $(seq 20); do
    left=$(remaining); log "attempt $attempt: $left calls left"
    [ "$left" = 0 ] && break
    (healthy && answers) || start_server || continue
    small_judges/bin/python -u harness/run.py --config "$CFG" --concurrency 8 >> "$LOGS/run_${CONFIG}_full.log" 2>&1 &
    HPID=$!
    while kill -0 $HPID 2>/dev/null; do
        sleep 120
        if ! answers; then
            log "server not answering; stopping harness and restarting server"
            kill $HPID; wait $HPID 2>/dev/null; break
        fi
    done
    wait $HPID 2>/dev/null
done
small_judges/bin/python analysis/metrics.py --config "$CONFIG" > "$LOGS/metrics_$CONFIG.log" 2>&1
log "finished; $(remaining) calls left; metrics -> results/results_<config>.md"
