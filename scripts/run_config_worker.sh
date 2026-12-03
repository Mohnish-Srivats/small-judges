#!/usr/bin/env bash
# One shard of a config run on one GPU node (all GPUs Slurm gives the job serve one model copy). Many of these run at once (one per Slurm job,
# scripts/run_config.sbatch); they share work by claiming whole traces:
#   - claim = mkdir results/<config>/claims/<trace_id> (atomic, so no two workers take one trace)
#   - each worker loop writes its own results/<config>/calls_<job>_<loop>.jsonl
#   - the harness treats a call as done if it succeeded in ANY calls*.jsonl, and the metrics
#     read all of them and drop duplicates
#   - the vLLM server is restarted if it stops answering (it hung once on 2x PCIe A100)
#   - when no trace is left to claim, the worker re-runs traces claimed by jobs that are no
#     longer running (killed, time limit), then exits and frees its GPUs
# Usage: scripts/run_config_worker.sh <config.yaml> <hf model id> <served name> [loops] [conc/loop]
set -uo pipefail
CFG=${1:?config yaml}; MODEL=${2:?hf model id}; NAME=${3:?served name}
LOOPS=${4:-2}; CONC=${5:-4}
GPUS=${CUDA_VISIBLE_DEVICES:-0,1}; MAX_LEN=65536
# one port per job, so several jobs on one node don't share (or kill) each other's server
# SHARD_ID/SHARD_PORT let several workers share one Slurm job (one per GPU), e.g. SHARD_ID=<job>-g1
PORT=${SHARD_PORT:-$((8100 + ${SLURM_JOB_ID:-0} % 800))}
export JUDGE_BASE_URL=http://localhost:$PORT/v1
cd "$(dirname "$0")/.."
PY=small_judges/bin/python
CONFIG=$($PY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")
RES=results/$CONFIG; CLAIMS=$RES/claims; LOGS=results/logs
JOB=${SHARD_ID:-${SLURM_JOB_ID:-local}}; ME="${JOB}@$(hostname -s)"
mkdir -p "$CLAIMS" "$LOGS"
export GPU_UTIL=0.97   # --disable-custom-all-reduce left no room for a 65k request (2026-11-15)
log() { echo "[$(date '+%F %T')] [$ME] $*"; }

answers() { curl -s -m 120 "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$NAME\",\"prompt\":\"hi\",\"max_tokens\":1}" | grep -q choices; }

SERVER_PGID=
stop_server() {
    [ -n "$SERVER_PGID" ] || return 0
    kill -TERM -- -"$SERVER_PGID" 2>/dev/null; sleep 20; kill -KILL -- -"$SERVER_PGID" 2>/dev/null; sleep 5
    SERVER_PGID=
}

start_server() {
    stop_server
    log "starting server"
    # own process group, so stop_server kills this job's server (and its engine workers) only
    setsid scripts/serve_vllm.sh "$MODEL" "$NAME" $PORT $GPUS $MAX_LEN >> "$LOGS/vllm_${NAME}_$JOB.log" 2>&1 &
    SERVER_PGID=$!
    for _ in $(seq 120); do answers && { log "server ready"; return 0; }; sleep 15; done
    log "server did not come up"; return 1
}

# traces with calls still to run, most work first ("<trace_id> <calls left>"); same rule as the
# harness: a call is done once it succeeded, or failed to parse twice (kept as a failed verdict)
todo() { $PY harness/run.py --config "$CFG" --todo; }

owner_alive() {   # claim dir holds the owning job id; "local" owners count as alive
    local o; o=$(cat "$1/owner" 2>/dev/null | cut -d@ -f1); o=${o%%-*}   # <job>-g1 -> <job>
    # no owner yet: the claimer is between mkdir and writing owner (workers starting together
    # raced here and ran a trace twice, 2026-11-22); count a fresh claim as alive
    if [ -z "$o" ]; then
        [ $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || echo 0) )) -lt 120 ] && return 0
        return 1
    fi
    [ "$o" = local ] && return 0
    squeue -h -j "$o" -t R 2>/dev/null | grep -q .
}

run_trace() {   # $1 trace, $2 loop number
    $PY -u harness/run.py --config "$CFG" --traces "$1" --concurrency "$CONC" \
        --out "$RES/calls_${JOB}_$2.jsonl" >> "$LOGS/run_${CONFIG}_${JOB}_$2.log" 2>&1
}

worker_loop() {   # $1 loop number: claim and run traces until none are left
    local n=$1 t left
    while :; do
        local got=
        while read -r t left; do
            if mkdir "$CLAIMS/$t" 2>/dev/null; then
                echo "$ME" > "$CLAIMS/$t/owner"; got=$t; break
            fi
            # claimed by a job that is gone: take it over
            if ! owner_alive "$CLAIMS/$t" && mkdir "$CLAIMS/$t.takeover" 2>/dev/null; then
                echo "$ME" > "$CLAIMS/$t/owner"; rmdir "$CLAIMS/$t.takeover"; got=$t; break
            fi
        done < <(todo)
        [ -z "$got" ] && { log "loop $n: nothing left to claim"; return; }
        log "loop $n: trace $got ($left calls)"
        local try
        for try in 1 2 3 4 5; do           # retries failed calls; a sample can fail to parse
            run_trace "$got" "$n"
            [ -z "$(todo | grep "^$got ")" ] && break
            answers || { log "loop $n: server not answering; waiting for restart"; sleep 60; }
        done
    done
}

answers || start_server || exit 1
PIDS=()
for n in $(seq "$LOOPS"); do worker_loop "$n" & PIDS+=($!); sleep 5; done
alive() { for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
# watchdog: restart the server if it hangs while the loops are running
while alive; do
    sleep 120
    alive || break
    answers || { log "server not answering; restarting"; start_server; }
done
log "worker done; $(todo | wc -l) traces still have calls left"
[ "$(todo | wc -l)" = 0 ] && $PY analysis/metrics.py --config "$CONFIG" > "$LOGS/metrics_$CONFIG.log" 2>&1 \
    && log "metrics written ($(tail -1 "$LOGS/metrics_$CONFIG.log"))"
stop_server
