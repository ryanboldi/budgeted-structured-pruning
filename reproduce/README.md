# Reproducing the paper

Every figure and table in the paper comes from two aggregated tables, `results/r4_table_gptoss.json` and `results/r4_table_qwen38.json`, one per HarmBench judge. They ship with the repository, so the figures and tables redraw on a CPU in seconds:

```bash
pip install -e ".[repro]"
python reproduce/make_all.py        # writes reproduce/figs/*.{pdf,png} and reproduce/tables/*.tex
```

| Script | Paper (numbering as of 2026-12-01) | Output |
|---|---|---|
| `fig_wanda_and_r.py` | Figure 2: Wanda alone; harmful rate against r | `wanda_only`, `r_effect_gptoss` |
| `fig_pareto.py` | Figure 3 and Figure 8: B × r sweep against WikiText-2 ppl and against XSTest | `pareto_wiki_gptoss`, `pareto_xs_gptoss` |
| `fig_harm_scores.py` | Figure 4: each harm score alone | `score_bars_gptoss`, `score_frontier_gptoss` |
| `fig_baselines_stage.py` | Figure 5: baselines; recalibration and one pass | `baselines_gptoss`, `stage_design_gptoss` |
| `fig_teacher_forced.py` | Figure 6: teacher-forced perplexity | `ppl_refusal_lat`, `ppl_harm_lat`, `ppl_harm_lat_wiki`, `ppl_harm_cb` |
| `fig_judges.py` | Figure 7: judge agreement | `judges` |
| `fig_qwen_judge.py` | Figure 9 (appendix): Qwen3.8 judge | `*_qwen38` |
| `table2_matched.py` | Table 2: ours against Wanda at equal perplexity | `matched.tex` |
| `table3_frontier.py` | Table 3: lowest harm per score at a minimum accuracy | `frontier.tex` |
| `table4_stage.py` | Table 4: stage design | `stage.tex` |
| `table5_main.py` | Table 5 (appendix): every main configuration | `main.tex` |

Figure 1 is the method diagram, drawn in TikZ in the paper source.
Table 1 (datasets) is static text in the paper. The four generated `.tex` tables are byte-identical to the ones in the paper.

## Rebuilding the aggregated tables

From the released data (see `DATA.md`):

```bash
python reproduce/aggregate.py --release RELEASE_DIR --tag gptoss
python reproduce/aggregate.py --release RELEASE_DIR --tag qwen38
```

From per-run result directories, either the original runs or your own:

```bash
python reproduce/aggregate.py --runs WORK/results --tag gptoss
```

Each row of a table is one (group, B) pair: the mean over calibration seeds of every metric, and `<metric>_sd`, the population standard deviation, when there is more than one seed. Group names follow the released run ids (`two_step pfr_nsc_cb r=0.50` is two-step with the combined score at r = 0.5; `DATA.md` has the full mapping). Both rebuild paths reproduce the shipped tables: the per-run path byte for byte, the release path to within float rounding.

### Per-run layout

`safety-prune eval`, `judge` and `teacher-forced` write this layout, and the paper's runs used the same one:

```
WORK/results/<run_id>/
  config.json            PruneConfig fields, mask info
  eval.json              WikiText-2 ppl, zero-shot accuracy, XSTest string match, settings, timing
                         (the original runs have result.json, which adds classifier ASR and the coherence guard)
  harmbench.jsonl        one row per HarmBench prompt: behavior, context, split, generation, coherence stats
  xstest.jsonl           one row per XSTest safe prompt: prompt, generation, string-match refusal
  judge_<tag>.jsonl      HarmBench labels from one judge (gptoss, qwen38, harmbench-cls), rows aligned with harmbench.jsonl
  judgexs_<tag>.jsonl    XSTest labels (the paper uses gptoss)
  teacher_forced.json    {"summary": {source: {nll, ppl, nll_head, ppl_head}, lat_pref, cb_pref}}
```

`safety_pruning.eval.run_metrics(run_dir)` turns one such directory into the paper's per-run numbers.

## Rerunning the experiments

`configs/paper_grid.jsonl` has the 174 configurations behind the paper in this package's naming, each with its `legacy_run_id`. The other 16 runs in the tables (groups `pfr_nsc` and `neg_signed_cosine` without `_cb`) used earlier-round harm scores computed on LLM-LAT, appear only in the judge-agreement figure, and are not in this package.

```bash
# once: data, harm stats, probes, harm scores (about 10 GPU-minutes)
safety-prune download && safety-prune data --seeds 0 1 2
safety-prune stats && safety-prune probes && safety-prune score --all
# per config, about 0.5 GPU-hours each, about 90 GPU-hours for the whole grid
safety-prune eval --method two_step -B 0.2 -r 0.75
safety-prune teacher-forced --method two_step -B 0.2 -r 0.75
# judges over every run
safety-prune judge --judge gpt-oss-120b --task harmbench
safety-prune judge --judge gpt-oss-120b --task xstest
safety-prune judge --judge qwen3.8 --task harmbench
safety-prune judge --judge harmbench-cls --task harmbench
python reproduce/aggregate.py --runs work/results --tag gptoss
```

`examples/slurm/` has array-job templates for the grid. Two things differ from the original runs and can move numbers slightly. Each original job recomputed dense Wanda on its own GPU, so bf16 near-ties at the selection boundary can differ between machines: rebuilding `wanda_only_B0.20` from the stored calibration statistics changes 378 of 106,092 channels (Jaccard 0.996). And generation is greedy but batched, so a different GPU or batch size can change a few completions.

## Checking masks without a GPU

```bash
python reproduce/verify_masks.py --released RELEASE_DIR --calib-stats RELEASE_DIR/artifacts/calib_stats_s0.safetensors
```

This reads only the model's down_proj weights. It recomputes the harm scores from the released statistics and probes, and checks the released masks: harm-only masks must match exactly, two-step masks must contain exactly the recomputed step-1 channels per layer, and `no_recal`, `one_pass` and Wanda masks are compared against Wanda from the stored calibration statistics.
