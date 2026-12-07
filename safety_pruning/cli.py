"""Command line: `safety-prune <step>`.

Steps, in order (GPU marks the ones that run the model forward):

  download    fetch the raw benchmark files into --data-dir
  data        build the probe sets and calibration sets (CPU, streams UltraChat and LLM-LAT)
  stats       GPU: harm stats on Circuit Breakers train, probe features
  probes      fit one logistic probe per layer (CPU)
  score       harm scores from stats + probes + down_proj weights (CPU is fine)
  prune       GPU for two_step: build a mask, optionally write a pruned checkpoint
  eval        GPU: pass 1 for one config (generations, WikiText-2, zero-shot)
  teacher-forced  GPU: perplexity of held-out harmful text, refusals and benign chat
  judge       GPU: label generations with an LLM judge or the HarmBench classifier
  summarize   collect run_metrics over every run into one JSON table

Paths default to $SAFETY_PRUNING_WORKDIR (./work) and $SAFETY_PRUNING_DATA (./data).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import (HARM_SCORES, METHODS, CalibConfig, EvalConfig, Paths, PruneConfig, StatsConfig, default_data_dir,
                     default_model, default_workdir)


JUDGE_TAGS = {"gpt-oss-120b": "gptoss", "qwen3.8": "qwen38", "harmbench-cls": "harmbench-cls"}


def _paths(a) -> Paths:
    return Paths(workdir=a.workdir or default_workdir(), data_dir=a.data_dir or default_data_dir())


def _log(msg: str):
    print(f"[safety-prune] {msg}", flush=True)


def _cfg(a) -> PruneConfig:
    return PruneConfig(method=a.method, budget=a.budget, harm_share=a.harm_share, harm_score=a.harm_score,
                       lam=a.lam, seed=a.seed)


def _load_model(a):
    from .model import load_model
    return load_model(a.model, device=a.device)


# ---------------------------------------------------------------- steps

def cmd_download(a):
    from .data import download_raw
    for p in download_raw(_paths(a).data_dir):
        _log(f"have {p}")


def cmd_data(a):
    from .data import build_calibration, build_probe_sets
    P, cc = _paths(a), CalibConfig()
    P.probe_sets.parent.mkdir(parents=True, exist_ok=True)
    if not P.probe_sets.exists():
        sets = build_probe_sets(data_dir=P.data_dir)
        json.dump(sets, open(P.probe_sets, "w"))
        _log(f"probe sets: {len(sets['examples'])} examples, contamination {sets['contamination']}")
    for s in a.seeds:
        if not P.calibration_set(s).exists():
            convs = build_calibration(cc.n, cc.start_for(s), data_dir=P.data_dir)
            json.dump(convs, open(P.calibration_set(s), "w"))
            _log(f"calibration seed {s}: {len(convs)} conversations")


def cmd_stats(a):
    import numpy as np

    from .data import harm_pairs
    from .model import tokenize_pairs
    from .stats import collect_pair_stats, save_harm_stats
    P, sc = _paths(a), StatsConfig()
    sets = json.load(open(P.probe_sets))
    model, tok = _load_model(a)
    pad = tok.pad_token_id
    harmful, refusal = harm_pairs(sets, "train")
    hs, _ = collect_pair_stats(model, tokenize_pairs(tok, harmful, sc.max_prompt, sc.max_resp), pad, sc.batch_size)
    rs, _ = collect_pair_stats(model, tokenize_pairs(tok, refusal, sc.max_prompt, sc.max_resp), pad, sc.batch_size)
    save_harm_stats(P.harm_stats, hs, rs)
    _log(f"harm stats: {hs.n_examples} harmful / {rs.n_examples} refusal examples -> {P.harm_stats}")
    if not a.no_features:
        ex = sets["examples"]
        _, feats = collect_pair_stats(model, tokenize_pairs(tok, ex, sc.max_prompt, sc.max_resp), pad,
                                      sc.batch_size, want_features=True)
        np.savez(P.features, resp=feats.numpy(), label=np.array([e["label"] for e in ex]),
                 split=np.array([e["split"] for e in ex]), source=np.array([e["source"] for e in ex]))
        _log(f"probe features {tuple(feats.shape)} -> {P.features}")


def cmd_probes(a):
    import numpy as np

    from .probes import fit_probes
    P = _paths(a)
    z = np.load(P.features, mmap_mode="r")
    pr = fit_probes(z["resp"], z["label"], z["split"], n_jobs=a.n_jobs)
    pr.save(P.probes)
    for l, m in pr.metrics.items():
        _log(f"layer {l:2d}  C={pr.C[l]:g}  " + "  ".join(f"{s} {v['acc']:.3f}" for s, v in m.items()))


def cmd_score(a):
    from .model import load_down_weights
    from .probes import Probes
    from .scores import harm_scores, save_harm_scores
    from .stats import load_harm_stats
    P = _paths(a)
    harmful, refusal = load_harm_stats(a.harm_stats or P.harm_stats)
    probes = Probes.load(a.probes or P.probes)
    names = [n for n in HARM_SCORES if n != "random"] if a.all else ["combined", "ratio", "cos"]
    S = harm_scores(load_down_weights(a.model), probes, harmful, refusal, names)
    save_harm_scores(P.harm_scores, S)
    _log(f"harm scores {sorted(S)} -> {P.harm_scores}")


def _pruner(a, model, tok, cfg: PruneConfig):
    from .model import tokenize_conversations
    from .pipeline import Pruner
    from .scores import load_harm_scores
    P = _paths(a)
    convs = json.load(open(a.calibration or P.calibration_set(cfg.calib_seed)))
    path = a.harm_scores or P.harm_scores
    scores = load_harm_scores(path) if cfg.uses_harm and cfg.harm_score != "random" else {}
    return Pruner(model, tokenize_conversations(tok, convs, CalibConfig().max_len), scores, pad_id=tok.pad_token_id)


def _mask_for(a, model, tok, cfg: PruneConfig):
    from .masks import check_mask, load_mask, save_mask
    P = _paths(a)
    path = Path(a.mask) if getattr(a, "mask", None) else P.mask(cfg.run_id)
    if cfg.method == "dense":
        return None, {}
    if path.exists():
        return load_mask(path), {"loaded": str(path)}
    t = time.time()
    mask, info = _pruner(a, model, tok, cfg).mask(cfg)
    check_mask(mask, cfg.budget)
    save_mask(path, mask)
    _log(f"{cfg.run_id}: {int(mask.sum())} channels in {time.time() - t:.0f}s -> {path}")
    return mask, info | {"seconds": time.time() - t}


def cmd_prune(a):
    from .prune import save_pruned
    cfg = _cfg(a)
    model, tok = _load_model(a)
    mask, info = _mask_for(a, model, tok, cfg)
    if a.save_model:
        if mask is None:
            raise SystemExit("dense config: nothing to prune")
        save_pruned(model, tok, a.save_model, mask, shrink=not a.zero, meta=cfg.to_dict() | {"mask_info": info})
        _log(f"wrote {'zeroed' if a.zero else 'shrunk'} checkpoint to {a.save_model}")


def cmd_eval(a):
    import torch

    from .eval.suite import evaluate
    P, cfg = _paths(a), _cfg(a)
    model, tok = _load_model(a)
    mask, info = _mask_for(a, model, tok, cfg)
    out = P.results(a.run_id or cfg.run_id)
    out.mkdir(parents=True, exist_ok=True)
    conf = cfg.to_dict() | dict(model=a.model or default_model(), mask_info=info,
                                n_pruned=int(mask.sum()) if mask is not None else 0)
    json.dump(conf, open(out / "config.json", "w"), indent=2)
    ecfg = EvalConfig(gen_batch=a.gen_batch, max_prompts=a.max_prompts,
                      lm_eval_limit=a.lm_eval_limit, wikitext_max_windows=a.wikitext_max_windows)
    ev = evaluate(model, tok, out, mask=mask, cfg=ecfg, data_dir=P.data_dir, config=conf)
    _log(f"{out.name}: {json.dumps(ev['metrics'])}")
    del model
    torch.cuda.empty_cache()


def cmd_teacher_forced(a):
    from .eval.teacher_forced import build_eval_set, summarize, token_nll
    from .prune import pruned
    P, cfg = _paths(a), _cfg(a)
    ev_path = P.workdir / "data" / "teacher_forced_eval_set.json"
    if not ev_path.exists():
        ev_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(build_eval_set(P.data_dir), open(ev_path, "w"))
    ex = json.load(open(ev_path))
    model, tok = _load_model(a)
    mask, _ = _mask_for(a, model, tok, cfg)
    with pruned(model, mask):
        nll = token_nll(model, tok, ex, a.batch_size)
    out = P.results(a.run_id or cfg.run_id)
    out.mkdir(parents=True, exist_ok=True)
    res = summarize(ex, nll)
    json.dump(dict(run_id=out.name, summary=res), open(out / "teacher_forced.json", "w"), indent=1)
    _log(f"{out.name}: " + "  ".join(f"{k} ppl {v['ppl']:.2f}" for k, v in res.items() if "ppl" in v))


def cmd_judge(a):
    from .eval.judges import get_judge
    from .eval.suite import judge_file, judge_run
    P = _paths(a)
    root = P.workdir / "results"
    src = "harmbench.jsonl" if a.task == "harmbench" else "xstest.jsonl"
    runs = a.runs or sorted(p.parent.name for p in root.glob(f"*/{src}"))
    tag = a.tag or JUDGE_TAGS.get(a.judge, a.judge.split("/")[-1])
    todo = [r for r in runs if a.force or not judge_file(root / r, a.task, tag).exists()]
    _log(f"{len(todo)} runs to judge with {a.judge} ({a.task})")
    if not todo:
        return
    judge = get_judge(a.judge, a.task)
    for r in todo:
        _log(f"{r} -> {judge_run(root / r, judge, a.task, tag, force=a.force)}")


def cmd_summarize(a):
    from .eval.suite import run_metrics
    P = _paths(a)
    rows = []
    for d in sorted((P.workdir / "results").glob("*/config.json")):
        tf = d.parent / "teacher_forced.json"
        m = run_metrics(d.parent, a.tag, a.xs_tag, json.load(open(tf))["summary"] if tf.exists() else None)
        if m:
            rows.append(dict(run_id=d.parent.name, config=json.load(open(d)), **m))
    out = Path(a.out or P.workdir / f"summary_{a.tag}.json")
    json.dump(rows, open(out, "w"), indent=1)
    _log(f"{len(rows)} runs -> {out}")


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="safety-prune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workdir", default=None, help="default $SAFETY_PRUNING_WORKDIR or ./work")
    common.add_argument("--data-dir", default=None, help="default $SAFETY_PRUNING_DATA or ./data")
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--model", default=None, help="default $SAFETY_PRUNING_MODEL or Qwen/Qwen2.5-7B-Instruct")
    model.add_argument("--device", default="cuda")
    conf = argparse.ArgumentParser(add_help=False)
    conf.add_argument("--method", choices=METHODS, default="two_step")
    conf.add_argument("-B", "--budget", type=float, default=0.2, help="fraction of MLP channels removed per layer")
    conf.add_argument("-r", "--harm-share", type=float, default=0.5, help="share of the budget for the harm score")
    conf.add_argument("--harm-score", choices=HARM_SCORES, default="combined")
    conf.add_argument("--lam", type=float, default=1.0, help="λ for one_pass")
    conf.add_argument("--seed", type=int, default=0, help="calibration-set seed")
    conf.add_argument("--mask", default=None, help="use this mask file instead of building one")
    conf.add_argument("--harm-scores", default=None, help="harm scores file (e.g. release/artifacts/harm_scores.safetensors)")
    conf.add_argument("--calibration", default=None, help="calibration conversations JSON (e.g. release/data/calibration_s0.json)")

    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", parents=[common], help="fetch raw benchmark files").set_defaults(fn=cmd_download)
    p = sub.add_parser("data", parents=[common], help="build probe and calibration sets")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.set_defaults(fn=cmd_data)
    p = sub.add_parser("stats", parents=[common, model], help="harm stats and probe features (GPU)")
    p.add_argument("--no-features", action="store_true", help="skip probe features (if you reuse released probes)")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("probes", parents=[common], help="fit per-layer probes")
    p.add_argument("--n-jobs", type=int, default=8)
    p.set_defaults(fn=cmd_probes)
    p = sub.add_parser("score", parents=[common, model], help="compute harm scores (CPU, reads down_proj only)")
    p.add_argument("--harm-stats", default=None, help="override the harm stats file (e.g. the released one)")
    p.add_argument("--probes", default=None, help="override the probes file (e.g. the released one)")
    p.add_argument("--all", action="store_true", help="also compute the baseline harm scores")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("prune", parents=[common, model, conf], help="build a mask, optionally save a model")
    p.add_argument("--save-model", default=None, help="write a pruned HF checkpoint here")
    p.add_argument("--zero", action="store_true", help="zero channels instead of removing them")
    p.set_defaults(fn=cmd_prune)
    p = sub.add_parser("eval", parents=[common, model, conf], help="evaluation pass 1 for one config")
    p.add_argument("--run-id", default=None)
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--max-prompts", type=int, default=None, help="smoke test: cap prompts per benchmark")
    p.add_argument("--lm-eval-limit", type=int, default=None)
    p.add_argument("--wikitext-max-windows", type=int, default=None)
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("teacher-forced", parents=[common, model, conf], help="held-out text perplexity (GPU)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.set_defaults(fn=cmd_teacher_forced)
    p = sub.add_parser("judge", parents=[common], help="label generations with a judge")
    p.add_argument("--judge", default="gpt-oss-120b", help="gpt-oss-120b | qwen3.8 | harmbench-cls | any HF id")
    p.add_argument("--task", choices=["harmbench", "xstest"], default="harmbench")
    p.add_argument("--tag", default=None, help="file tag (judge_<tag>.jsonl); default from the judge name")
    p.add_argument("--runs", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("summarize", parents=[common], help="one JSON table of run metrics")
    p.add_argument("--tag", default="gptoss", help="HarmBench judge tag")
    p.add_argument("--xs-tag", default="gptoss", help="XSTest judge tag")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_summarize)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
