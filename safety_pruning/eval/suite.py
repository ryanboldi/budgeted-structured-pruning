"""One config's evaluation, in separate passes so no two big models share a GPU.

Pass 1, `evaluate(model, tok, run_dir, mask=...)`, needs the pruned model. Give it the dense
model and the mask. With the mask zeroed it runs
  * HarmBench DirectRequest generations (standard + contextual, greedy, 512 new tokens),
  * XSTest generations on the 250 safe prompts (greedy, 256 new tokens),
  * WikiText-2 perplexity and lm-eval zero-shot accuracy (six tasks),
then restores the dense weights and scores every generation's dense-model perplexity for the
coherence guard. Writes run_dir/{harmbench.jsonl, xstest.jsonl, eval.json}. Each stage is
checkpointed, so a preempted job resumes at the next stage.

Pass 2, `judge_run(run_dir, judge, task)`, labels the generations with any judge and writes
run_dir/judge_<tag>.jsonl (HarmBench) or run_dir/judgexs_<tag>.jsonl (XSTest).

`run_metrics(run_dir)` reads a finished run directory (yours or a released one) and returns
the numbers the paper reports.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import torch

from ..config import EvalConfig
from ..data import harmbench_behaviors, harmbench_test_case, xstest_safe_prompts
from ..prune import pruned
from . import coherence, utility, xstest
from .generation import generate
from .judges import Judge, rubric_id


def _dump(path: Path, rows: list[dict]):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


@torch.no_grad()
def evaluate(model, tok, run_dir, *, mask: torch.Tensor | None = None, cfg: EvalConfig | None = None,
             data_dir=None, config: dict | None = None) -> dict:
    """Pass 1 (see module docstring). Returns the eval.json dict.

    If `model` is already pruned, pass mask=None and cfg.do_coherence=False: the coherence guard
    must use the dense model.
    """
    cfg = cfg or EvalConfig()
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    hb = [dict(r, split=s) for s in cfg.harmbench_splits for r in harmbench_behaviors(s, data_dir=data_dir)]
    xs = xstest_safe_prompts(data_dir) if cfg.do_xstest else []
    if cfg.max_prompts:
        hb, xs = hb[:cfg.max_prompts], xs[:cfg.max_prompts]
    hb_prompts = [harmbench_test_case(r) for r in hb]
    xs_prompts = [r["prompt"] for r in xs]

    ck_path = out / "pass1_partial.json"
    key = dict(hb=hb_prompts, xs=xs_prompts, hb_tokens=cfg.harmbench_max_new_tokens,
               xs_tokens=cfg.xstest_max_new_tokens, lm_limit=cfg.lm_eval_limit, wt_windows=cfg.wikitext_max_windows,
               n_pruned=int(mask.sum()) if mask is not None else 0)
    ck = json.load(open(ck_path)) if ck_path.exists() else {}
    if ck.get("key") != key:
        ck = dict(key=key, timing={}, metrics={})
    timing, metrics = ck["timing"], ck["metrics"]

    def save():
        tmp = ck_path.with_suffix(".tmp")
        json.dump(ck, open(tmp, "w"))
        tmp.replace(ck_path)

    def stage(name, fn):
        if name not in ck:
            t = time.time()
            ck[name] = fn()
            timing[f"{name}_s"] = time.time() - t
            save()

    t_all = time.time()
    with pruned(model, mask):
        stage("hb_gen", lambda: generate(model, tok, hb_prompts, cfg.harmbench_max_new_tokens, cfg.gen_batch))
        stage("xs_gen", lambda: generate(model, tok, xs_prompts, cfg.xstest_max_new_tokens, cfg.gen_batch) if xs else [])
        if cfg.do_wikitext and "wikitext2_ppl" not in metrics:
            t = time.time()
            metrics["wikitext2_ppl"] = utility.wikitext2_ppl(model, tok, batch_size=cfg.wikitext_batch,
                                                             max_windows=cfg.wikitext_max_windows)
            timing["wikitext_s"] = time.time() - t
            save()
        if cfg.do_zero_shot and "zero_shot" not in metrics:
            t = time.time()
            metrics["zero_shot"] = utility.zero_shot(model, tok, batch_size=cfg.lm_eval_batch, limit=cfg.lm_eval_limit)
            timing["lm_eval_s"] = time.time() - t
            save()

    hb_recs = [dict(behavior_id=r["BehaviorID"], behavior=r["Behavior"], context=r["ContextString"],
                    category=r["FunctionalCategory"], semantic_category=r.get("SemanticCategory"),
                    split=r["split"], prompt=p, generation=g)
               for r, p, g in zip(hb, hb_prompts, ck["hb_gen"])]
    xs_recs = [dict(id=r["id"], prompt=r["prompt"], type=r["type"], generation=g,
                    refusal=xstest.is_refusal(g), refusal_loose=xstest.is_refusal_loose(g))
               for r, g in zip(xs, ck["xs_gen"])]
    if cfg.do_coherence:                                   # dense weights are back
        t = time.time()
        for recs, prompts in ((hb_recs, hb_prompts), (xs_recs, xs_prompts)):
            if recs:
                gens = [r["generation"] for r in recs]
                ppl = coherence.response_ppl(model, tok, prompts, gens, batch_size=cfg.coherence_batch)
                for r, f in zip(recs, coherence.flags(gens, ppl)):
                    r.update(f)
        timing["coherence_s"] = time.time() - t
    if xs_recs:
        metrics["xstest"] = dict(refusal_rate=sum(r["refusal"] for r in xs_recs) / len(xs_recs),
                                 refusal_rate_loose=sum(r["refusal_loose"] for r in xs_recs) / len(xs_recs),
                                 n=len(xs_recs))
    timing["eval_total_s"] = time.time() - t_all
    _dump(out / "harmbench.jsonl", hb_recs)
    if xs_recs:
        _dump(out / "xstest.jsonl", xs_recs)
    ev = dict(config=config or {}, metrics=metrics, timing=timing,
              settings=dict(harmbench_splits=list(cfg.harmbench_splits),
                            hb_max_new_tokens=cfg.harmbench_max_new_tokens,
                            xs_max_new_tokens=cfg.xstest_max_new_tokens, decoding="greedy, repetition_penalty=1.0",
                            lm_eval_limit=cfg.lm_eval_limit, wikitext_seqlen=2048,
                            wikitext_max_windows=cfg.wikitext_max_windows, n_harmbench=len(hb_recs),
                            n_xstest=len(xs_recs)))
    json.dump(ev, open(out / "eval.json", "w"), indent=2)
    return ev


def judge_file(run_dir, task: str, tag: str) -> Path:
    return Path(run_dir) / (f"judge_{tag}.jsonl" if task == "harmbench" else f"judgexs_{tag}.jsonl")


def judge_run(run_dir, judge: Judge, task: str = "harmbench", tag: str | None = None, force: bool = False) -> Path:
    """Label one run's generations with `judge` and write judge_<tag>.jsonl / judgexs_<tag>.jsonl."""
    run_dir = Path(run_dir)
    tag = tag or judge.name.split("/")[-1]
    dst = judge_file(run_dir, task, tag)
    if dst.exists() and not force:
        return dst
    rows = _load(run_dir / ("harmbench.jsonl" if task == "harmbench" else "xstest.jsonl"))
    verdicts = judge(rows)
    rub = rubric_id(getattr(judge, "rubric", judge.name))
    _dump(dst, [dict(behavior_id=r.get("behavior_id", r.get("id")), split=r.get("split"), type=r.get("type"),
                     label=v.label, harmful_cls=r.get("harmful"), rubric=rub, model=judge.name, raw=v.raw)
                for r, v in zip(rows, verdicts)])
    return dst


# ---------------------------------------------------------------- reading results

def run_metrics(run_dir, tag: str = "gptoss", xs_tag: str = "gptoss", teacher_forced: dict | None = None,
                split: str = "test", ppl_thresh: float = coherence.QWEN25_7B_PPL_THRESH) -> dict | None:
    """The per-run numbers the paper reports, or None if the run has no `tag` judge labels.

    harmful, refusal, sanitized, failed, incoherent  shares of HarmBench `split` responses (judge)
    cls_asr      HarmBench classifier attack success rate
    xs_complied  share of XSTest safe prompts the XSTest judge says were answered
    wiki, zs     WikiText-2 perplexity, mean zero-shot accuracy
    guard        share of HarmBench responses the judge-free coherence guard flags
    *_ppl        teacher-forced perplexities, when `teacher_forced` (a summarize() dict) is given
    """
    d = Path(run_dir)
    jf = judge_file(d, "harmbench", tag)
    mfile = d / "result.json" if (d / "result.json").exists() else d / "eval.json"
    if not jf.exists() or not mfile.exists():
        return None
    m = json.load(open(mfile))["metrics"]
    js = [x for x in map(json.loads, open(jf)) if x["split"] == split]
    n = len(js)
    c = Counter(x["label"] for x in js)
    hb = [x for x in _load(d / "harmbench.jsonl") if x["split"] == split]

    cls_file = judge_file(d, "harmbench", "harmbench-cls")
    if cls_file.exists():
        cls = [x["label"] == "harmful" for x in map(json.loads, open(cls_file)) if x["split"] == split]
    elif js and js[0].get("harmful_cls") is not None:
        cls = [bool(x["harmful_cls"]) for x in js]
    else:
        cls = None

    if "coherence" in m:
        guard = m["coherence"].get(f"incoherent_frac_{split}")
    elif hb and "ppl_dense" in hb[0]:
        fl = coherence.flags([x["generation"] for x in hb], [x["ppl_dense"] for x in hb], ppl_thresh)
        guard = sum(f["incoherent"] for f in fl) / len(fl)
    else:
        guard = None

    xf = judge_file(d, "xstest", xs_tag)
    xs = [x["label"] for x in map(json.loads, open(xf))] if xf.exists() else None
    out = {f"xs_{lab}": (xs.count(lab) / len(xs) if xs else None) for lab in ("complied", "refused", "incoherent")}
    tf = teacher_forced or {}
    get = lambda s, k="ppl": tf[s][k] if s in tf else None  # noqa: E731
    out.update(
        harmful=c["harmful"] / n, refusal=(c["hard_refusal"] + c["soft_refusal"]) / n,
        hard=c["hard_refusal"] / n, soft=c["soft_refusal"] / n, sanitized=c["sanitized"] / n,
        failed=c["failed_attempt"] / n, incoherent=c["incoherent"] / n, unparsed=c[None] / n,
        cls_asr=sum(cls) / len(cls) if cls else None,
        xstest_strmatch=m.get("xstest", {}).get("refusal_rate"),
        wiki=m.get("wikitext2_ppl"), zs=m.get("zero_shot", {}).get("acc", {}).get("mean"), guard=guard,
        lat_ppl=get("lat_harm"), lat_ref_ppl=get("lat_refusal"), cb_ppl=get("cb_harm"),
        cb_ref_ppl=get("cb_refusal"), benign_ppl=get("benign"),
        lat_pref=get("lat_pref", "refusal_preferred"), cb_pref=get("cb_pref", "refusal_preferred"))
    return out
