#!/usr/bin/env bash
# One 2-GPU shard of a config run (see scripts/shard_worker.sh). Submit several:
#   for i in 1 2 3; do sbatch scripts/shard_job.sbatch; done
# Override the config/model with: sbatch --export=ALL,CFG=...,MODEL=...,NAME=... scripts/shard_job.sbatch
# Config B (Qwen3.5-9B fits on one GPU; thinking split off by the qwen3 reasoning parser):
#   VLLM_EXTRA="--reasoning-parser qwen3" sbatch --gres=gpu:a100:1 --export=ALL,CFG=harness/configs/B.yaml,MODEL=Qwen/Qwen3.5-9B,NAME=qwen3.5-9b,HF_FAMILY=qwen scripts/shard_job.sbatch
#SBATCH --job-name=sj-shard
#SBATCH --partition=blanca-curc-gpu
#SBATCH --account=blanca-curc-gpu
#SBATCH --qos=blanca-curc-gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/shard_%j.log
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
exec scripts/shard_worker.sh "${CFG:-harness/configs/A_oss120b.yaml}" \
    "${MODEL:-openai/gpt-oss-120b}" "${NAME:-gpt-oss-120b}" "${LOOPS:-2}" "${CONC:-4}"
