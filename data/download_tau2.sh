#!/usr/bin/env bash
# Download the τ²-bench airline results (4 trials x 50 tasks per model) into data/raw/,
# pinned to a fixed τ²-bench commit, and verify SHA256. These files are in the
# info/tasks/simulations format that AgentPex's tau_sq_importer reads.
# Note: the τ²-bench release has Claude 3.7 Sonnet; the AgentPex paper says 3.5.
set -euo pipefail

COMMIT=033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f
BASE="https://raw.githubusercontent.com/sierra-research/tau2-bench/${COMMIT}/data/tau2/results/final"
OUT="$(cd "$(dirname "$0")" && pwd)/raw"
mkdir -p "$OUT"

declare -A SHA=(
  [claude-3-7-sonnet-20250219_airline_default_gpt-4.1-2025-04-14_4trials.json]=40a2c6a246eab27db5cdefda895fbe7f44be78a23d300817248534aa606d66de
  [gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json]=31d19e79b8ddc5934a60701f913ff5fefb41dee5e68f7b813c26254ab2e2d5c8
  [o4-mini-2025-04-16_airline_default_gpt-4.1-2025-04-14_4trials.json]=6a3a354c9bce42b52905af096e9cea6f555548acbb17b567fd403c356df7b4ec
)

for f in "${!SHA[@]}"; do
  [ -f "$OUT/$f" ] || curl -sfL -o "$OUT/$f" "$BASE/$f"
  echo "${SHA[$f]}  $OUT/$f" | sha256sum -c -
done
