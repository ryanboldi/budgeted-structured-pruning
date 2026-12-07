# SLURM examples

Job scripts for running the pipeline on a SLURM cluster. They're templates: copy `env.example.sh` to `env.sh`, fill in your paths, and pass your cluster's partition, account and QoS on the `sbatch` command line.

| Script | What it runs | Rough cost |
|---|---|---|
| `prepare.sbatch` | download, data, stats, probes, score | ~10 GPU-minutes + CPU |
| `eval_grid.sbatch` | one config per array task: mask, eval pass 1, teacher-forced ppl | ~0.5 GPU-hours per config |
| `judge.sbatch` | an LLM judge or the HarmBench classifier over every run | ~4 H200-hours for gpt-oss-120b on 190 runs |

The paper's 150 round-4 configurations took about 55 GPU-hours on single L40S, A6000, A100, H200 and RTX 5090 GPUs, plus about 4 H200-hours for the gpt-oss judge and 1.5 RTX 5090 hours for the Qwen judge.
