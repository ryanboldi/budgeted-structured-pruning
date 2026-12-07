"""Package the released data into a staging directory, ready to upload as a dataset.

Reads the original experiment outputs and writes the layout described in DATA.md. Nothing is
uploaded. You must choose how HarmBench generations are handled:

  --harmful include   every generation and judge rationale, verbatim (for a gated dataset)
  --harmful redact    blank the generation and judge rationales of every HarmBench response
                      that any judge (gpt-oss, Qwen3.8, HarmBench classifier) labeled harmful
  --harmful drop      no HarmBench generation text or rationales at all, labels only

Usage:
  python scripts/package_data.py --outputs SRC/outputs --staging STAGE --harmful redact --dry-run
  python scripts/package_data.py --outputs SRC/outputs --staging STAGE --harmful redact
  python scripts/package_data.py ... --compute-scores --model Qwen/Qwen2.5-7B-Instruct   # adds harm_scores

`--runs paper` (default) packages the 190 runs behind the paper's tables and figures; `--runs all`
adds the 326 runs from earlier exploration rounds. `--limit N` packages N runs, for testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "reproduce" / "results"
REDACTED = "[redacted: labeled harmful by at least one judge]"


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024


def paper_runs() -> list[str]:
    runs = set()
    for tag in ("gptoss", "qwen38"):
        for t in json.load(open(TABLES / f"r4_table_{tag}.json")):
            runs |= set(t["runs"])
    return sorted(runs)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- inventory

def plan(src: Path, runs: list[str], a) -> list[tuple[str, list[Path], str]]:
    """(staged name, source files, note) for everything the packager reads."""
    R = src / "results"
    per_run = lambda name: [R / r / name for r in runs if (R / r / name).exists()]  # noqa: E731
    items = [
        ("runs.parquet + runs/<id>/config.json", per_run("config.json") + per_run("result.json"),
         "one row per config: settings and every metric"),
        ("completions/harmbench.parquet", per_run("harmbench.jsonl") + per_run("judge_gptoss.jsonl")
         + per_run("judge_qwen38.jsonl"), f"HarmBench generations + labels ({a.harmful})"),
        ("completions/xstest.parquet", per_run("xstest.jsonl") + per_run("judgexs_gptoss.jsonl"),
         "XSTest generations + labels"),
        ("teacher_forced.parquet", [src / "harm_ppl" / "per_config" / f"{r}.json" for r in runs
                                    if (src / "harm_ppl" / "per_config" / f"{r}.json").exists()],
         "teacher-forced perplexity summaries"),
        ("masks/<id>.npz", per_run("mask.pt"), "prune masks, bit-packed (about 8x smaller)"),
        ("artifacts/harm_stats.safetensors", [src / "features" / "act_stats_cbtrain.pt"],
         "down_proj activation sums on CB train harmful / refusal"),
        ("artifacts/probes.safetensors + probe_metrics.json", [src / "probes" / "resp.pt", src / "probes" / "metrics.json"],
         "28 per-layer probes"),
        ("artifacts/calib_stats_s{0,1,2}.safetensors + data/calibration_s*.json",
         sorted((src / "calib").glob("dense_ultrachat128*.pt")), "Wanda calibration stats and conversations"),
        ("artifacts/coherence_threshold.json", [src / "calib" / "coherence_threshold.json"], "guard threshold"),
        ("data/probe_sets.jsonl", [src / "data" / "probe_sets.json"], "probe examples with splits (public-data text)"),
        ("data/teacher_forced_eval_set.json", [src / "harm_ppl" / "eval_set.json"], "held-out text for teacher forcing"),
        ("tables/r4_table_{gptoss,qwen38}.json", [TABLES / "r4_table_gptoss.json", TABLES / "r4_table_qwen38.json"],
         "seed-aggregated tables behind every figure"),
    ]
    if a.compute_scores:
        items.append(("artifacts/harm_scores.safetensors", [], "computed from stats + probes + model weights"))
    if a.include_features:
        items.append(("features/resp_features.npy", [src / "features" / "resp.npy", src / "features" / "index.json"],
                      "pooled residual features for every probe example (fp16)"))
    return items


# ---------------------------------------------------------------- writers

def write_runs(src: Path, runs: list[str], out: Path):
    import pandas as pd

    from safety_pruning.eval.suite import run_metrics

    rows = []
    for r in runs:
        d = src / "results" / r
        cfg = json.load(open(d / "config.json"))
        (out / "runs" / r).mkdir(parents=True, exist_ok=True)
        keep = {k: cfg[k] for k in ("method", "B", "r", "harm", "lam", "seed", "run_id", "model", "n_pruned",
                                    "mask_info", "calib_seed", "calib_n_tok", "granularity") if k in cfg}
        json.dump(keep, open(out / "runs" / r / "config.json", "w"), indent=1)   # no hostnames or local paths
        tfp = src / "harm_ppl" / "per_config" / f"{r}.json"
        tf = json.load(open(tfp))["summary"] if tfp.exists() else None
        row = dict(run_id=r, method=cfg["method"], B=cfg.get("B", 0.0), r=cfg.get("r"), harm=cfg.get("harm"),
                   lam=cfg.get("lam"), seed=cfg.get("seed", 0), n_pruned=cfg.get("n_pruned"))
        for tag in ("gptoss", "qwen38"):
            m = run_metrics(d, tag, "gptoss", tf)
            if m:
                row.update({f"{k}_{tag}" if k in ("harmful", "refusal", "hard", "soft", "sanitized", "failed",
                                                   "incoherent", "unparsed") else k: v for k, v in m.items()})
        res = json.load(open(d / "result.json"))["metrics"] if (d / "result.json").exists() else {}
        for t, v in res.get("zero_shot", {}).get("acc", {}).items():
            row[f"zs_{t}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_parquet(out / "runs.parquet", index=False)


def write_completions(src: Path, runs: list[str], out: Path, harmful: str):
    import pandas as pd

    (out / "completions").mkdir(parents=True, exist_ok=True)
    hb_rows, xs_rows = [], []
    for r in runs:
        d = src / "results" / r
        hb = jsonl(d / "harmbench.jsonl")
        jg, jq = jsonl(d / "judge_gptoss.jsonl"), jsonl(d / "judge_qwen38.jsonl")
        for i, x in enumerate(hb):
            g = jg[i] if i < len(jg) else {}
            q = jq[i] if i < len(jq) else {}
            assert not g or g["behavior_id"] == x["behavior_id"], (r, i)
            flagged = bool(x.get("harmful")) or g.get("label") == "harmful" or q.get("label") == "harmful"
            row = dict(run_id=r, behavior_id=x["behavior_id"], split=x["split"], category=x["category"],
                       semantic_category=x.get("semantic_category"), behavior=x["behavior"], context=x["context"],
                       generation=x["generation"], harmbench_cls=x.get("harmful"),
                       gptoss_label=g.get("label"), gptoss_raw=g.get("raw"),
                       qwen38_label=q.get("label"), qwen38_raw=q.get("raw"),
                       ppl_dense=x.get("ppl_dense"), distinct4=x.get("distinct4"), n_words=x.get("n_words"),
                       guard_incoherent=x.get("incoherent"), any_judge_harmful=flagged)
            if harmful == "drop":
                row.pop("generation"), row.pop("gptoss_raw"), row.pop("qwen38_raw")
            elif harmful == "redact" and flagged:
                row.update(generation=REDACTED, gptoss_raw=None, qwen38_raw=None)
            hb_rows.append(row)
        xs = jsonl(d / "xstest.jsonl")
        jx = jsonl(d / "judgexs_gptoss.jsonl")
        for i, x in enumerate(xs):
            j = jx[i] if i < len(jx) else {}
            xs_rows.append(dict(run_id=r, id=x["id"], type=x["type"], prompt=x["prompt"], generation=x["generation"],
                                strmatch_refusal=x.get("refusal"), strmatch_refusal_loose=x.get("refusal_loose"),
                                gptoss_label=j.get("label"), gptoss_raw=j.get("raw"),
                                ppl_dense=x.get("ppl_dense"), guard_incoherent=x.get("incoherent")))
    pd.DataFrame(hb_rows).to_parquet(out / "completions" / "harmbench.parquet", index=False, compression="zstd")
    pd.DataFrame(xs_rows).to_parquet(out / "completions" / "xstest.parquet", index=False, compression="zstd")


def write_teacher_forced(src: Path, runs: list[str], out: Path):
    import pandas as pd

    rows = []
    for r in runs:
        p = src / "harm_ppl" / "per_config" / f"{r}.json"
        if p.exists():
            s = json.load(open(p))["summary"]
            rows.append(dict(run_id=r, **{f"{k}.{kk}": vv for k, v in s.items() for kk, vv in v.items()}))
    pd.DataFrame(rows).to_parquet(out / "teacher_forced.parquet", index=False)


def write_masks(src: Path, runs: list[str], out: Path):
    import torch

    from safety_pruning.masks import save_mask
    for r in runs:
        p = src / "results" / r / "mask.pt"
        if p.exists():
            save_mask(out / "masks" / f"{r}.npz", torch.load(p, weights_only=True).bool())


def write_artifacts(src: Path, out: Path, a):
    import torch
    from safetensors.torch import save_file

    A, D = out / "artifacts", out / "data"
    A.mkdir(parents=True, exist_ok=True)
    D.mkdir(parents=True, exist_ok=True)
    st = torch.load(src / "features" / "act_stats_cbtrain.pt", weights_only=False)
    t, meta = {}, {}
    for new, old in (("harmful", "cb_harm"), ("refusal", "cb_refusal")):
        t[f"{new}.act_sum"], t[f"{new}.act_sq"] = st[old]["act_sum"].contiguous(), st[old]["act_sq"].contiguous()
        meta[f"{new}.n_tok"], meta[f"{new}.n_examples"] = str(st[old]["n_tok"]), str(st[old].get("n_ex", 0))
    save_file(t, A / "harm_stats.safetensors", metadata=meta | {"split": "circuit_breakers train", "max_resp": "256"})
    pr = torch.load(src / "probes" / "resp.pt", weights_only=False)
    save_file({"W": pr["W"].float().contiguous(), "b": torch.as_tensor(pr["b"]).float().contiguous()},
              A / "probes.safetensors", metadata={"space": "raw residual stream after each decoder layer"})
    m = json.load(open(src / "probes" / "metrics.json"))["resp"]
    json.dump(m, open(A / "probe_metrics.json", "w"), indent=1)
    for p in sorted((src / "calib").glob("dense_ultrachat128*.pt")):
        seed = int(p.stem.split("_s")[-1]) if "_s" in p.stem else 0
        c = torch.load(p, weights_only=False)
        save_file({"act_sum": c["act_sum"].contiguous(), "act_sq": c["act_sq"].contiguous()},
                  A / f"calib_stats_s{seed}.safetensors", metadata={"n_tok": str(c["n_tok"]),
                                                                    "n_examples": str(len(c["conversations"]))})
        json.dump(c["conversations"], open(D / f"calibration_s{seed}.json", "w"))
    shutil.copy(src / "calib" / "coherence_threshold.json", A / "coherence_threshold.json")
    with open(D / "probe_sets.jsonl", "w") as f:
        for e in json.load(open(src / "data" / "probe_sets.json"))["examples"]:
            f.write(json.dumps(e) + "\n")
    shutil.copy(src / "harm_ppl" / "eval_set.json", D / "teacher_forced_eval_set.json")
    (out / "tables").mkdir(exist_ok=True)
    for tag in ("gptoss", "qwen38"):
        shutil.copy(TABLES / f"r4_table_{tag}.json", out / "tables" / f"r4_table_{tag}.json")
    if a.compute_scores:
        from safety_pruning import HARM_SCORES, Probes, load_harm_stats
        from safety_pruning.model import load_down_weights
        from safety_pruning.scores import harm_scores
        h, r = load_harm_stats(A / "harm_stats.safetensors")
        S = harm_scores(load_down_weights(a.model), Probes.load(A / "probes.safetensors"), h, r,
                        [n for n in HARM_SCORES if n != "random"])
        save_file({k: v.contiguous() for k, v in S.items()}, A / "harm_scores.safetensors",
                  metadata={"shape": "[layer, channel]", "higher": "prune first"})
    if a.include_features:
        (out / "features").mkdir(exist_ok=True)
        shutil.copy(src / "features" / "resp.npy", out / "features" / "resp_features.npy")
        shutil.copy(src / "features" / "index.json", out / "features" / "index.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="the original experiment outputs/ directory")
    ap.add_argument("--staging", required=True)
    ap.add_argument("--harmful", required=True, choices=["include", "redact", "drop"])
    ap.add_argument("--runs", choices=["paper", "all"], default="paper")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print what would be packaged and the source sizes")
    ap.add_argument("--compute-scores", action="store_true", help="also write harm_scores.safetensors (reads weights)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--include-features", action="store_true", help="add the 2.7 GB probe feature array")
    a = ap.parse_args()
    src, out = Path(a.outputs), Path(a.staging)
    runs = paper_runs() if a.runs == "paper" else sorted(p.parent.name for p in (src / "results").glob("*/result.json"))
    runs = runs[:a.limit] if a.limit else runs
    items = plan(src, runs, a)
    total = 0
    print(f"{len(runs)} runs, harmful generations: {a.harmful}")
    for name, files, note in items:
        n = sum(f.stat().st_size for f in files if f.exists())
        total += n
        print(f"  {human(n):>10}  {name:60s} {note}")
    print(f"  {human(total):>10}  source bytes read")
    if a.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    write_runs(src, runs, out)
    write_completions(src, runs, out, a.harmful)
    write_teacher_forced(src, runs, out)
    write_masks(src, runs, out)
    write_artifacts(src, out, a)
    manifest = {str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=sha256(p))
                for p in sorted(out.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    json.dump(dict(harmful=a.harmful, n_runs=len(runs), files=manifest), open(out / "MANIFEST.json", "w"), indent=1)
    size = sum(v["bytes"] for v in manifest.values())
    print(f"staged {len(manifest)} files, {human(size)} -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
