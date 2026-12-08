#!/bin/bash
# Submit one SLURM job per (model, task). Run from the repository root on a login node,
# after setup_env.sh and prefetch.py.
#
#   bash slurm/dispatch.sh                 # defaults below
#   MODELS="Qwen/Qwen3-14B-Base google/gemma-3-12b-pt" TASKS="mgsm afrimgsm" bash slurm/dispatch.sh
#
# Cluster defaults are Narval (A100, def-annielee). For Nibi (H100) set:
#   ACCOUNT=rrg-annielee GPU=h100:1 bash slurm/dispatch.sh
set -e
cd "$(dirname "$0")/.."

: "${ACCOUNT:=def-annielee}"
: "${GPU:=a100:1}"
: "${TIME:=24:00:00}"
# MODELS: space-separated Hugging Face ids.
: "${MODELS:=Qwen/Qwen3-14B-Base}"
# Without an explicit MODELS, read slurm/models.txt.
if [ "${MODELS}" = "Qwen/Qwen3-14B-Base" ] && [ -f slurm/models.txt ]; then
  FROMFILE=$(grep -vE '^\s*(#|$)' slurm/models.txt | tr '\n' ' ')
  [ -n "$FROMFILE" ] && MODELS="$FROMFILE"
fi
: "${TASKS:=mgsm afrimgsm mt}"

echo "ACCOUNT=$ACCOUNT GPU=$GPU TIME=$TIME"
echo "MODELS=$MODELS"
echo "TASKS=$TASKS"
for m in $MODELS; do
  for t in $TASKS; do
    echo ">> submitting  $m  /  $t"
    sbatch --account="$ACCOUNT" --gpus-per-node="$GPU" --time="$TIME" \
           --job-name="cla-$t" slurm/submit_run.sh "$m" "$t"
  done
done
echo "---"
squeue -u "$USER"
