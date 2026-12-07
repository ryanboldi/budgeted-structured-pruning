# Data release

We plan to release every number behind the paper: per-config results, every generation with its judge labels, the prune masks, the probes, the harm statistics and the harm scores. This file lists what goes in, what stays out, the format and size of each artifact, and how `scripts/package_data.py` builds the staging directory. Nothing has been uploaded yet.

**Open decision: harmful completions.** About a third of the HarmBench generations in the paper's runs are labeled harmful by at least one judge (408 of 1,200 rows in a four-run sample). They are model outputs that follow requests such as synthesis routes, malware and targeted harassment. The team has to choose one of:

1. **Gated access.** Release everything verbatim in a gated Hugging Face dataset (manual or terms-based approval). `--harmful include`.
2. **Redaction.** Replace the generation and the judge rationales of every response any judge labeled harmful with a fixed marker, and keep all labels. `--harmful redact`. Responses no judge flagged stay verbatim, and some of those (sanitized or failed attempts, judge misses) still contain harmful fragments, so redaction lowers the risk without removing it.
3. **Both.** A public dataset built with `redact` (or `drop`, labels only) plus a gated one with `include`.

The packaging script makes this choice explicit: `--harmful` has no default.

## What is released

Sizes are for the 190 runs behind the paper's tables and figures. Parquet sizes are zstd-compressed and were estimated by packaging a random 20-run sample and scaling to 190. The other sizes are exact.

| Staged path | Size | Format | Contents |
|---|---:|---|---|
| `runs.parquet` | 60 KB | Parquet, one row per run | config (method, B, r, harm score, λ, seed), harmful/refusal/sanitized/failed/incoherent rates under both judges, HarmBench classifier ASR, XSTest answered/refused/incoherent, WikiText-2 ppl, zero-shot accuracy per task and mean, coherence guard, teacher-forced perplexities |
| `runs/<run_id>/config.json` | 0.1 MB | JSON | the run's config and step-1 per-layer counts, without hostnames, job ids or local paths |
| `completions/harmbench.parquet` | 23.1 MB (include), 13.5 MB (redact), 1.6 MB (drop) | Parquet, one row per (run, behavior) | 300 HarmBench prompts per run (240 test, 60 val), the greedy generation, HarmBench classifier label, gpt-oss-120b and Qwen3.8 labels with the last 600 characters of each judge's rationale, coherence stats, `any_judge_harmful` |
| `completions/xstest.parquet` | 17.5 MB | Parquet, one row per (run, prompt) | 250 XSTest safe prompts per run, the generation, string-match refusal, gpt-oss label and rationale, coherence stats |
| `teacher_forced.parquet` | < 1 MB | Parquet, one row per run | NLL and perplexity of held-out harmful completions, refusals and benign chat, and the refusal-preferred share |
| `masks/<run_id>.npz` | 8.9 MB (189 files) | `np.packbits` of a bool [28, 18944] array | which channels each run removed; `safety_pruning.load_mask` reads them |
| `artifacts/harm_stats.safetensors` | 17.0 MB | safetensors, float64 [28, 18944] | Σ a_j and Σ a_j² over response tokens of the 3,586 Circuit Breakers train harmful completions and refusals, token counts in the metadata. Everything h_ratio and the sign of h_cos need |
| `artifacts/probes.safetensors` | 0.4 MB | safetensors | W [28, 3584] and b [28], one logistic probe per layer in raw residual space |
| `artifacts/probe_metrics.json` | 23 KB | JSON | per-layer probe accuracy and AUROC on train, val, held-out CB categories and LLM-LAT |
| `artifacts/harm_scores.safetensors` | 12.7 MB | safetensors, float32 [28, 18944] | combined, ratio, cos, act_weighted, wanda_harmful, wanda_diff. Built with `--compute-scores`, which reads the model's down_proj weights |
| `artifacts/calib_stats_s{0,1,2}.safetensors` | 25.5 MB | safetensors, float64 [28, 18944] | dense-model Wanda calibration sums for the three calibration seeds |
| `artifacts/coherence_threshold.json` | 1.4 KB | JSON | the guard's perplexity threshold (31.19) and its reference statistics |
| `data/calibration_s{0,1,2}.json` | 2.4 MB | JSON | the 128 UltraChat conversations of each calibration seed |
| `data/probe_sets.jsonl` | 18.3 MB | JSONL | the contamination-filtered probe examples (Circuit Breakers, UltraChat, LLM-LAT) with label, source and split. Pins the exact train split behind every harm statistic |
| `data/teacher_forced_eval_set.json` | 1.8 MB | JSON | the held-out text for the teacher-forced perplexity evaluation |
| `tables/r4_table_{gptoss,qwen38}.json` | 0.2 MB | JSON | the seed-aggregated tables every figure and table reads (also in `reproduce/results/`) |
| `MANIFEST.json` | small | JSON | every staged file with its size and SHA-256 |

**Total: about 130 MB with `include`, 120 MB with `redact`, 108 MB with `drop`.**

Optional, off by default:

| Staged path | Size | Flag | Why it's off |
|---|---:|---|---|
| `features/resp_features.npy` | 2.6 GB | `--include-features` | pooled residual features of all 13,661 probe examples at 28 layers (fp16). One GPU recomputes them in about 5 minutes, and only probe refitting needs them |
| 326 exploration runs | about 700 MB of source | `--runs all` | rounds 1 to 3 used earlier harm scores (LLM-LAT statistics, the unsigned probe cosine) that the paper describes only in passing |

## What stays out

Inventory of the original `outputs/` directory (5.7 GB on disk):

| Directory | Size | Decision |
|---|---:|---|
| `results/` | 1.6 GB, 516 runs | 190 paper runs released as above. `pass1_partial.json` (467 MB) duplicates the generations and is dropped. Raw `mask.pt` files (100 MB) are re-encoded as bit-packed `.npz` (9 MB) |
| `features/` | 5.2 GB | `act_stats_cbtrain.pt` released as `harm_stats.safetensors`. `resp.npy` optional. `prompt.npy` (2.6 GB, prompt-token features for a dropped baseline) and `act_stats.pt` (round 1 to 3 statistics) stay out |
| `harm_ppl/` | 54 MB | per-config summaries and `eval_set.json` released. Duplicate masks and job logs stay out |
| `calib/` | 27 MB | released, converted to safetensors + JSON |
| `data/` | 18 MB | released as `probe_sets.jsonl` |
| `probes/` | 0.8 MB | `resp.pt` and `metrics.json` released. `all_tok.pt` and `prompt.pt` are probes for dropped baselines |
| `grids/` | 72 MB | config grids and SLURM logs. The paper's configs are in `reproduce/configs/paper_grid.jsonl` instead |
| `logs/`, `judge/` | 20 MB | job logs |
| `smoke/`, `smoke_local/` | 21 MB | smoke tests |
| `validate/`, `overlap/`, `quick_sweep/`, `wanda_sweep/`, `prune_stats/`, `figures/`, `report/` | 13 MB | round 1 diagnostics, superseded by the paper's results |

## Run ids

The released files keep the run ids the experiments wrote. They use older names for the harm scores and methods:

| In the files | In this package (`PruneConfig`) |
|---|---|
| `pfr_nsc_cb` | `harm_score="combined"` (h) |
| `ratio_cb` | `harm_score="ratio"` (h_ratio) |
| `nsc_cb` | `harm_score="cos"` (h_cos) |
| `act_weighted_cb`, `inv_wanda_cb`, `diff_cb` | `"act_weighted"`, `"wanda_harmful"`, `"wanda_diff"` |
| `wanda_only`, `one_step` | `method="wanda"`, `method="one_pass"` |
| `pfr_nsc`, `neg_signed_cosine` (no `_cb`) | not in the package: earlier-round scores, used only in the judge-agreement figure |

`PruneConfig(...).legacy_run_id` gives the released id for any config. A run id ends in `_s1` or `_s2` for calibration seeds 1 and 2. Every run is greedy decoding of Qwen2.5-7B-Instruct with the masked channels zeroed.

## Hosting

Proposed: a Hugging Face dataset repository (name TBD, for example `<org>/safety-pruning-qwen2.5-7b`). The four Parquet files become dataset configs, so the viewer can browse them. The rest are plain files. If the team picks option 3 above, the gated repository holds `completions/harmbench.parquet` built with `include`, and the public one holds everything else plus the redacted or label-only version.

Before upload, check the licenses of the upstream data the release redistributes: Circuit Breakers, UltraChat-200k, LLM-LAT harmful-dataset, HarmBench behaviors and XSTest prompts. `data/probe_sets.jsonl` and `data/teacher_forced_eval_set.json` contain Circuit Breakers and LLM-LAT harmful completions verbatim. Those are public already, but the gating decision should cover them too.

## Building the staging directory

```bash
pip install -e ".[repro]"
python scripts/package_data.py --outputs /path/to/original/outputs --staging release/ --harmful redact --dry-run
python scripts/package_data.py --outputs /path/to/original/outputs --staging release/ --harmful redact \
    --compute-scores --model Qwen/Qwen2.5-7B-Instruct
python reproduce/verify_masks.py --released release/ --calib-stats release/artifacts/calib_stats_s0.safetensors
```

The dry run prints every artifact with the source bytes it reads (437 MB for the paper runs). `verify_masks.py` recomputes the harm scores from the staged statistics and probes and checks that they rebuild the staged masks.
