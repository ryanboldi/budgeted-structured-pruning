"""Per-run results -> the seed-aggregated tables every figure and table reads.

From per-run directories (what `safety-prune eval / judge / teacher-forced` write, and the
layout the paper's runs used):
  python reproduce/aggregate.py --runs WORK/results --tag gptoss
  python reproduce/aggregate.py --runs WORK/results --teacher-forced DIR --tag qwen38
From the released data:
  python reproduce/aggregate.py --release RELEASE --tag gptoss

Per-run layout: <run_id>/config.json, result.json or eval.json, harmbench.jsonl, judge_<tag>.jsonl,
judgexs_gptoss.jsonl, and teacher_forced.json (or --teacher-forced DIR/<run_id>.json).

Writes reproduce/results/r4_table_<tag>.json (override with --out). One row per (group, B):
the mean over calibration seeds of each metric in COLS, plus <metric>_sd (population sd) when
there is more than one seed. The repository ships both tables, so the figure and table scripts
run without the data download.

Groups use the run-id names of the released data (see DATA.md for the mapping to this
package's names): `two_step pfr_nsc_cb r=0.50` is two_step with the combined score at r = 0.5.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from safety_pruning.eval.suite import run_metrics

HERE = Path(__file__).resolve().parent
COLS = ["harmful", "cls_asr", "incoherent", "zs", "wiki", "xs_complied", "xs_incoherent", "cb_ppl", "benign_ppl",
        "lat_ppl", "lat_ref_ppl", "cb_ref_ppl", "refusal", "failed", "xs_refused"]
# Groups from the previous round that the judge-agreement figure also uses.
EXTRA = ("two_step pfr_nsc r=0.50", "harm_only pfr_nsc", "two_step neg_signed_cosine r=0.50",
         "harm_only neg_signed_cosine")


def family(cfg: dict, run: str) -> str:
    if run == "dense":
        return "dense"
    m = cfg["method"]
    if m == "wanda_only":
        return "wanda"
    if m == "harm_only":
        return f"harm_only {cfg['harm']}"
    if m == "one_step":
        return f"one_step {cfg['harm']} λ={cfg['lam']:g}"
    return f"{m} {cfg['harm']} r={cfg['r']:.2f}"


def keep(group: str) -> bool:
    return group in ("dense", "wanda") or "_cb" in group or group in EXTRA


def collect(runs_dir: Path, tf_dir: Path, tag: str) -> list[dict]:
    rows = defaultdict(list)
    for f in runs_dir.glob("*/config.json"):
        cfg, run = json.load(open(f)), f.parent.name
        if cfg.get("smoke"):
            continue
        fam = family(cfg, run)
        if not keep(fam):
            continue
        tfp = tf_dir / f"{run}.json" if tf_dir else f.parent / "teacher_forced.json"
        tf = json.load(open(tfp))["summary"] if tfp.exists() else None
        mt = run_metrics(f.parent, tag, "gptoss", tf)
        if mt is None:
            continue
        rows[(fam, 0.0 if run == "dense" else round(cfg["B"], 3))].append(mt | dict(run=run))
    return aggregate(rows)


def collect_release(release: Path, tag: str) -> list[dict]:
    """Same table from the released runs.parquet (one row per run, metrics suffixed by judge)."""
    import pandas as pd

    df = pd.read_parquet(release / "runs.parquet")
    per_judge = ("harmful", "refusal", "failed", "incoherent")
    rows = defaultdict(list)
    for rec in df.to_dict("records"):
        rec = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        cfg, run = json.load(open(release / "runs" / rec["run_id"] / "config.json")), rec["run_id"]
        fam = family(cfg, run)
        if not keep(fam) or rec.get(f"harmful_{tag}") is None:
            continue
        mt = {k: rec.get(f"{k}_{tag}" if k in per_judge else k) for k in COLS + ["guard"]}
        rows[(fam, 0.0 if run == "dense" else round(cfg["B"], 3))].append(mt | dict(run=run))
    return aggregate(rows)


def aggregate(rows: dict) -> list[dict]:
    table = []
    for (fam, B), rs in sorted(rows.items()):
        agg = dict(group=fam, B=B, n=len(rs), runs=[r["run"] for r in rs])
        for k in COLS + ["guard"]:
            v = [r[k] for r in rs if r[k] is not None]
            agg[k] = float(np.mean(v)) if v else None
            agg[k + "_sd"] = float(np.std(v)) if len(v) > 1 else None
        table.append(agg)
    return [t for t in table if t["B"] in (0.0, 0.1, 0.2, 0.3) or (t["group"] == "wanda" and t["B"] <= 0.4)]


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", help="directory of <run_id>/ result folders")
    src.add_argument("--release", help="the released data directory (runs.parquet + runs/)")
    ap.add_argument("--teacher-forced", default=None, help="directory of <run_id>.json teacher-forced summaries")
    ap.add_argument("--tag", default="gptoss", help="HarmBench judge: gptoss or qwen38")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.release:
        table = collect_release(Path(a.release), a.tag)
    else:
        table = collect(Path(a.runs), Path(a.teacher_forced) if a.teacher_forced else None, a.tag)
    out = Path(a.out) if a.out else HERE / "results" / f"r4_table_{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(table, open(out, "w"), indent=1)
    print(f"{len(table)} rows -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
