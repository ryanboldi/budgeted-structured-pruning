#!/bin/bash
# Data, harm statistics, probes and harm scores. Run once before eval_grid.sbatch.
# The GPU part (stats) takes about 10 minutes on one H200.
#
#   sbatch --partition=<partition> examples/slurm/prepare.sbatch
#
#SBATCH --job-name=sp-prepare
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sp-prepare-%j.out
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PY -m safety_pruning.cli download
$PY -m safety_pruning.cli data --seeds 0 1 2
$PY -m safety_pruning.cli stats
$PY -m safety_pruning.cli probes --n-jobs 16
$PY -m safety_pruning.cli score --all
