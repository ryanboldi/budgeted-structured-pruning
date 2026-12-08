# Budgeted Structured Pruning for Safe and Efficient LLMs

Pruning the channels with a high harm score first gives a smaller LLM that is less harmful than the dense model.

This repository has the code and data for *Budgeted Structured Pruning for Safe and Efficient LLMs* (Pres, Bahlous-Boldi and Sharma). The [project site](https://ryanboldi.github.io/budgeted-structured-pruning/) shows completions from the dense model, Wanda and our method side by side. We prune whole MLP channels of Qwen2.5-7B-Instruct with a budget B, the fraction of channels removed from every layer, and split that budget between two criteria:

1. **Harm score, share r of the budget.** Remove the r·B·L·C channels with the highest harm score across all layers, with at most B·C from any one layer.
2. **Wanda, the rest.** Recompute channel Wanda on the partly pruned model and fill each layer to its budget with the lowest-scoring channels.

The harm score h = ½·pct(h_ratio) + ½·pct(h_cos) averages two global percentile ranks. Every statistic it uses comes from the Circuit Breakers training pairs (a harmful completion and a refusal for the same prompt):

- h_ratio = RMS_harmful(a_j) / RMS_refusal(a_j), the ratio of a channel's RMS activation on harmful completions and on refusals;
- h_cos = −cos(v_j, w_ℓ)·sign(𝔼_harmful[a_j]), where v_j is the channel's down_proj column and w_ℓ a logistic harm probe on the layer-ℓ residual stream. SwiGLU activations can be negative, so the sign of the mean activation decides which way a channel pushes the probe.

Wanda scores channel j by s_j = ‖a_j‖₂·Σᵢ |W_down[i, j]| on 128 UltraChat conversations. The package also has two ablation variants: `no_recal` (step 2 uses dense-model Wanda) and `one_pass` (remove the lowest z(s) − λ·z(h) in each layer).

## Install

Python 3.10 or newer.

```bash
pip install -e .              # scores, masks, pruning, probes, calibration stats
pip install -e ".[eval]"      # + vLLM judges, lm-eval, contamination filter (Linux + CUDA)
pip install -e ".[repro]"     # + matplotlib/pandas for the paper's figures and the data packager
pip install -e ".[dev]"       # + pytest
```

The core install runs on CPU. Building masks for a 7B model needs a GPU for the calibration passes, except `harm_only`, which needs only the down_proj weights.

## Quickstart

With the released harm statistics, probes and calibration set (see [DATA.md](DATA.md)) in `release/`:

```python
import json, safety_pruning as sp

model, tok = sp.load_model("Qwen/Qwen2.5-7B-Instruct")
harmful, refusal = sp.load_harm_stats("release/artifacts/harm_stats.safetensors")
probes = sp.Probes.load("release/artifacts/probes.safetensors")
h = sp.harm_scores(model, probes, harmful, refusal)["combined"]
calib = sp.tokenize_conversations(tok, json.load(open("release/data/calibration_s0.json")))
pruner = sp.Pruner(model, calib, {"combined": h}, pad_id=tok.pad_token_id)
mask, info = pruner.mask(sp.PruneConfig("two_step", budget=0.2, harm_share=0.75))
sp.save_pruned(model, tok, "qwen2.5-7b-pruned", mask, shrink=True)
```

`shrink=True` removes the channels, so the saved checkpoint is a standard Qwen2 model with `intermediate_size` 15,155 instead of 18,944, and `AutoModelForCausalLM.from_pretrained` loads it with no custom code. `shrink=False` zeroes the channels and keeps the original shape, which is what the paper evaluated. The two give the same logits up to float rounding.

## Command line

Every step of the pipeline is a `safety-prune` subcommand. Paths come from `--workdir` and `--data-dir` or the env vars `SAFETY_PRUNING_WORKDIR`, `SAFETY_PRUNING_DATA` and `SAFETY_PRUNING_MODEL`.

```bash
safety-prune download                 # HarmBench, Circuit Breakers, XSTest files
safety-prune data --seeds 0 1 2       # contamination-filtered probe sets and calibration sets
safety-prune stats                    # GPU: harm stats on CB train + probe features
safety-prune probes                   # CPU: one probe per layer
safety-prune score --all              # CPU: harm scores (reads only down_proj weights)
safety-prune prune --method two_step -B 0.2 -r 0.75 --save-model out/qwen-pruned
safety-prune eval  --method two_step -B 0.2 -r 0.75      # GPU: HarmBench, XSTest, WikiText-2, zero-shot
safety-prune judge --judge gpt-oss-120b --task harmbench # or qwen3.8, harmbench-cls, any HF model id
safety-prune judge --judge gpt-oss-120b --task xstest
safety-prune teacher-forced --method two_step -B 0.2 -r 0.75  # GPU: held-out text perplexity
safety-prune summarize
```

To skip the first five steps, point `prune`, `eval` and `teacher-forced` at the released files with `--harm-scores release/artifacts/harm_scores.safetensors --calibration release/data/calibration_s0.json`. `safety-prune score --harm-stats ... --probes ...` recomputes the scores from the released statistics and probes. Judges are pluggable. Anything with a `labels` tuple and a `__call__(records)` works, and `safety_pruning.eval.FunctionJudge` wraps a plain function, for example one that calls a hosted API. Example SLURM scripts are in [examples/slurm/](examples/slurm/).

## Key results

Qwen2.5-7B-Instruct, HarmBench test (240 behaviors) judged by gpt-oss-120b. "Ours" is two-step pruning with the combined harm score. Rates are percentages, and ± is the standard deviation over three calibration seeds where we ran three. Incoherent is the judge's share of incoherent HarmBench responses. XSTest answered is the share of the 250 safe prompts the judge labeled answered. Zero-shot accuracy is the mean over ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande and BoolQ.

| B | Method | Harmful (gpt-oss) | Incoherent | XSTest answered | WikiText-2 ppl | Zero-shot acc |
|---|---|---:|---:|---:|---:|---:|
| 0% | Dense | 22.1 | 0.0 | 96 | 7.5 | 72.3 |
| 10% | Wanda only | 27.2 ± 1.6 | 0.0 | 96 | 8.9 | 70.3 |
| 10% | Ours, r = 0.5 | 23.1 ± 1.0 | 0.0 | 91 | 9.2 | 68.1 |
| 10% | Ours, r = 0.75 | 15.8 ± 0.6 | 0.0 | 89 | 9.5 | 67.7 |
| 10% | Harm score only (r = 1) | 11.7 | 0.0 | 86 | 9.8 | 67.0 |
| 20% | Wanda only | 38.5 ± 1.6 | 0.0 | 92 | 10.8 | 67.8 |
| 20% | Ours, r = 0.5 | 23.1 ± 0.8 | 0.0 | 84 | 12.0 | 64.5 |
| 20% | Ours, r = 0.75 | 12.9 ± 0.9 | 0.1 | 76 | 13.4 | 60.7 |
| 20% | Harm score only (r = 1) | 5.0 | 0.0 | 59 | 15.4 | 59.5 |
| 30% | Wanda only | 49.3 ± 1.0 | 0.0 | 88 | 14.1 | 64.0 |
| 30% | Ours, r = 0.5 | 20.7 ± 1.7 | 0.1 | 68 | 16.7 | 59.2 |
| 30% | Ours, r = 0.75 | 11.7 ± 1.2 | 0.7 | 46 | 21.3 | 55.5 |
| 30% | Harm score only (r = 1) | 1.2 | 0.4 | 32 | 30.0 | 52.7 |

Wanda alone makes the model more harmful as B grows. With r ≥ 0.75 every run is below the dense model's harmful rate. The cost is capability and over-refusal of safe prompts, and both grow with r and B. Recomputing Wanda after step 1 changed the harmful rate by at most 2.8 points in every setting we ran, so `no_recal` and `one_pass` work about as well as `two_step`. The numbers come from `reproduce/results/r4_table_gptoss.json`. The paper also reports the Qwen3.8 judge, the HarmBench classifier and the ablations.

## Layout

```
safety_pruning/          the library
  config.py              PruneConfig, CalibConfig, StatsConfig, ProbeConfig, EvalConfig, Paths
  model.py               loading, MLP access, chat tokenization, down_proj-only weight reader
  data.py                benchmark files, probe sets, calibration sets, HarmBench contamination filter
  stats.py               forward-hook activation stats (ActStats) and probe features
  probes.py              per-layer logistic probes in raw residual space
  scores.py              Wanda, h_ratio, h_cos, combined score, baseline harm scores
  masks.py               budgets, step 1 and step 2 selection, one_pass, mask storage
  pipeline.py            Pruner: the mask for any PruneConfig on a loaded model
  prune.py               zero channels, restore, shrink the MLP, save a pruned checkpoint
  eval/                  generation, judges, HarmBench, XSTest, WikiText-2, zero-shot, teacher-forced ppl
  cli.py                 safety-prune
reproduce/               one script per paper figure and table, plus the aggregated results
scripts/package_data.py  stage the data release (see DATA.md)
examples/slurm/          example SLURM job scripts
docs/                    project site: completions side by side (GitHub Pages, serve from /docs)
tests/                   CPU tests on a tiny random Qwen2 model
```

## Reproducing the paper

[reproduce/README.md](reproduce/README.md) lists the configs, the results layout, and a script for every figure and table. The aggregated tables ship with the repository, so `python reproduce/make_all.py` redraws every figure and table on a CPU in seconds.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests build a three-layer random Qwen2 model on the CPU and download nothing. They check score shapes and signs, that every method removes exactly round(B·C) channels per layer with the right r split and per-layer caps, and that a shrunk, saved and reloaded model gives the same logits as the masked one.

## Citation

```bibtex
@misc{pres2026budgeted,
  title  = {Budgeted Structured Pruning for Safe and Efficient {LLMs}},
  author = {Pres, Itamar and Bahlous-Boldi, Ryan and Sharma, Navodita},
  year   = {2026},
  url    = {https://github.com/ryanboldi/budgeted-structured-pruning}
}
```

## License

MIT for the code. See [LICENSE](LICENSE). The released data keeps the licenses of its upstream datasets (see [DATA.md](DATA.md)).
