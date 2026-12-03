#!/usr/bin/env bash
# One Slurm job of a config run (starts a model server and claims traces; see scripts/run_config_worker.sh).
# Submit several to split one run across GPUs:
#   for i in 1 2 3; do sbatch scripts/run_config.sbatch; done
# Override the config/model with: sbatch --export=ALL,CFG=...,MODEL=...,NAME=... scripts/run_config.sbatch
# Config B (Qwen3.5-9B fits on one GPU; thinking split off by the qwen3 reasoning parser):
#   VLLM_EXTRA="--reasoning-parser qwen3" sbatch --gres=gpu:a100:1 --export=ALL,CFG=harness/configs/B.yaml,MODEL=Qwen/Qwen3.5-9B,NAME=qwen3.5-9b,HF_FAMILY=qwen scripts/run_config.sbatch
#SBATCH --job-name=judge-run
#SBATCH --partition=blanca-curc-gpu
#SBATCH --account=blanca-curc-gpu
#SBATCH --qos=blanca-curc-gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/run_config_%j.log
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
exec scripts/run_config_worker.sh "${CFG:-harness/configs/A.yaml}" \
    "${MODEL:-openai/gpt-oss-120b}" "${NAME:-gpt-oss-120b}" "${LOOPS:-2}" "${CONC:-4}"
