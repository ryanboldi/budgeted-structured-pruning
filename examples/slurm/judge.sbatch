#!/bin/bash
# Label every run's HarmBench and XSTest generations with an LLM judge (vLLM).
# gpt-oss-120b needs one 80+ GB GPU; about 4 H200-hours for the paper's 190 runs.
#
#   sbatch --partition=<partition> examples/slurm/judge.sbatch gpt-oss-120b
#   sbatch --partition=<partition> examples/slurm/judge.sbatch qwen3.8
#   sbatch --partition=<partition> examples/slurm/judge.sbatch harmbench-cls
#
#SBATCH --job-name=sp-judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/sp-judge-%j.out
set -euo pipefail
source "$(dirname "$0")/env.sh"
JUDGE=${1:-gpt-oss-120b}
$PY -m safety_pruning.cli judge --judge "$JUDGE" --task harmbench
if [ "$JUDGE" = "gpt-oss-120b" ]; then
  $PY -m safety_pruning.cli judge --judge "$JUDGE" --task xstest
fi
