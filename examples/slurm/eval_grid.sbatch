#!/bin/bash
# One job array task per config in a grid file: build the mask, run eval pass 1, then
# teacher-forced perplexity. About 0.5 GPU-hours per config on one H200 or L40S.
#
#   sbatch --array=0-173 --partition=<partition> examples/slurm/eval_grid.sbatch reproduce/configs/paper_grid.jsonl
#
#SBATCH --job-name=sp-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/sp-eval-%A_%a.out
set -euo pipefail
source "$(dirname "$0")/env.sh"
GRID=$1
ARGS=$($PY - "$GRID" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
c = [json.loads(l) for l in open(sys.argv[1]) if l.strip()][int(sys.argv[2])]
print(f"--method {c['method']} -B {c['budget']} -r {c['harm_share']} --harm-score {c['harm_score']} "
      f"--lam {c['lam']} --seed {c['seed']}")
PY
)
$PY -m safety_pruning.cli eval $ARGS
$PY -m safety_pruning.cli teacher-forced $ARGS
