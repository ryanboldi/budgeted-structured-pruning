# Copy to env.sh and edit. Sourced by the job scripts in this folder.
# Compute nodes often can't see your home directory, so keep caches on shared storage.
export REPO=/path/to/budgeted-structured-pruning             # this repository
export SAFETY_PRUNING_WORKDIR=$REPO/work          # stats, probes, scores, masks, results
export SAFETY_PRUNING_DATA=$REPO/data             # raw benchmark files (safety-prune download)
export SAFETY_PRUNING_MODEL=Qwen/Qwen2.5-7B-Instruct
export HF_HOME=/path/to/shared/huggingface-cache
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY=$REPO/.venv/bin/python
cd "$REPO"
