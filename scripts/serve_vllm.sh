#!/usr/bin/env bash
# Start a local OpenAI-compatible vLLM server for a judge model.
#   scripts/serve_vllm.sh [hf_model_id] [served_name] [port] [gpus] [max_model_len]
#   default: openai/gpt-oss-20b as "gpt-oss-20b" on port 8000, GPU 0, 131072 context
#   gpt-oss-120b (~65 GB) needs both A100-40GBs, split by tensor parallelism:
#   GPU_UTIL=0.97 scripts/serve_vllm.sh openai/gpt-oss-120b gpt-oss-120b 8000 0,1 65536
#   (its weights take 34.4 GiB per card, so the default 0.90 cap leaves no KV cache)
#   On one H200 (Config D, 2026-11-22) it fits on a single GPU; force the kernels A used on the
#   A100s (vLLM picks others on Hopper), and skip the DeepGEMM warm-up (deep_gemm isn't installed;
#   speed only, outputs unaffected):
#   VLLM_USE_DEEP_GEMM=0 VLLM_EXTRA="--moe-backend marlin --attention-backend TRITON_ATTN" \
#     scripts/serve_vllm.sh openai/gpt-oss-120b gpt-oss-120b 8000 0 65536
# Weights live in the IVC group model dir (one HF_HOME per model family);
# compile caches are per user on PetaLibrary (home has a 2 GB quota).
set -euo pipefail

MODEL=${1:-openai/gpt-oss-20b}
NAME=${2:-gpt-oss-20b}
PORT=${3:-8000}
GPU=${4:-0}                                         # e.g. 0 or 0,1
MAX_LEN=${5:-131072}
TP=$(echo "$GPU" | tr ',' '\n' | wc -l)                 # one tensor-parallel shard per GPU

M=/pl/active/pl_ivc-group/models
FAMILY=${HF_FAMILY:-$(basename "$MODEL" | cut -d- -f1-2)}   # gpt-oss-20b -> gpt-oss; HF_FAMILY=qwen for Qwen
export HF_HOME=$M/$FAMILY
export HF_HUB_OFFLINE=1                             # weights must already be downloaded
mkdir -p "$M/caches/$USER"/{vllm,triton,inductor}
export XDG_CACHE_HOME=$M/caches/$USER/vllm
export TRITON_CACHE_DIR=$M/caches/$USER/triton
export TORCHINDUCTOR_CACHE_DIR=$M/caches/$USER/inductor
# vLLM 0.21 needs the CUDA 13 runtime (libcudart.so.13) from the group's cuda13compat dir.
# Its forward-compat libcuda (580) is only needed on nodes whose driver is older than 580
# (e.g. the 550 driver); on newer drivers (590 on bgpu-curc4) it would downgrade libcuda.
CUDA13=$M/cuda13compat/root/usr/local/cuda-13.0
DRIVER_MAJOR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRIVER_MAJOR" -lt 580 ]; then
    export LD_LIBRARY_PATH=$CUDA13/compat:$CUDA13/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}
else
    export LD_LIBRARY_PATH=$CUDA13/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}
fi
export CUDA_VISIBLE_DEVICES=$GPU

# Serve from the local snapshot folder: we skip the repo's duplicate original/ and metal/
# weights, and huggingface_hub then refuses the repo id offline as an "incomplete snapshot".
SNAP=$(ls -d "$HF_HOME/hub/models--${MODEL//\//--}/snapshots/"* | head -1)
echo "serving $MODEL from $SNAP (revision $(basename "$SNAP"))"

ROOT=$(cd "$(dirname "$0")/.." && pwd)
exec "$ROOT/small_judges/bin/vllm" serve "$SNAP" \
    --served-model-name "$NAME" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
    --enable-prefix-caching \
    ${VLLM_EXTRA:-}                                  # e.g. VLLM_EXTRA=--disable-custom-all-reduce
