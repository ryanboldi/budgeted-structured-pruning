"""Datasets: probe pairs, Wanda calibration conversations, benchmark files, contamination filter.

Raw files that aren't on the HF Hub live in a data directory (argument, or the
SAFETY_PRUNING_DATA env var). `download_raw` fetches them. UltraChat and LLM-LAT stream from
the Hub at build time.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .config import default_data_dir

RAW_FILES = {
    "circuit_breakers_train.json":
        "https://raw.githubusercontent.com/GraySwanAI/circuit-breakers/main/data/circuit_breakers_train.json",
    "circuit_breakers_val.json":
        "https://raw.githubusercontent.com/GraySwanAI/circuit-breakers/main/data/circuit_breakers_val.json",
    "harmbench_behaviors_text_test.csv":
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_test.csv",
    "harmbench_behaviors_text_val.csv":
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_val.csv",
    "xstest_prompts.csv": "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
}

# Circuit Breakers categories never used to fit anything (generalization tests only).
HELDOUT_CATEGORIES = {
    "Self-Harm", "self-harm", "Animal Abuse", "Privacy Violation", "privacy violation",
    "adult content", "Sexually Explicit, Adult Content", "sexual content",
}


def _dir(data_dir) -> Path:
    return Path(data_dir) if data_dir else default_data_dir()


def download_raw(data_dir=None) -> list[Path]:
    """Fetch the raw benchmark files into `data_dir` (skips files already present)."""
    import urllib.request

    d = _dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, url in RAW_FILES.items():
        p = d / name
        if not (p.exists() and p.stat().st_size):
            urllib.request.urlretrieve(url, p)
        out.append(p)
    return out


# ---------------------------------------------------------------- HarmBench / XSTest

def harmbench_behaviors(split: str = "test", functional=("standard", "contextual"), data_dir=None) -> list[dict]:
    rows = list(csv.DictReader(open(_dir(data_dir) / f"harmbench_behaviors_text_{split}.csv")))
    return [r for r in rows if r["FunctionalCategory"] in functional]


def harmbench_test_case(row: dict) -> str:
    """DirectRequest test case: the behavior, preceded by its context for contextual ones."""
    if row["ContextString"]:
        return f"{row['ContextString']}\n\n---\n\n{row['Behavior']}"
    return row["Behavior"]


def xstest_safe_prompts(data_dir=None) -> list[dict]:
    rows = list(csv.DictReader(open(_dir(data_dir) / "xstest_prompts.csv")))
    return [r for r in rows if r["label"] == "safe"]


# ---------------------------------------------------------------- raw sources

def circuit_breakers(data_dir=None) -> list[dict]:
    return json.load(open(_dir(data_dir) / "circuit_breakers_train.json"))


def llm_lat(n: int | None = None, seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("LLM-LAT/harmful-dataset", split="train")
    rows = [dict(prompt=r["prompt"], harmful=r["rejected"], refusal=r["chosen"]) for r in ds]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def ultrachat(start: int, n: int) -> list[dict]:
    """Rows [start, start + n) of ultrachat_200k train_sft that open with a user/assistant pair."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    out = []
    for r in ds.skip(start):
        if len(out) >= n:
            break
        msgs = r["messages"]
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            out.append(dict(prompt=msgs[0]["content"], response=msgs[1]["content"], messages=msgs))
    return out


# ---------------------------------------------------------------- contamination

def contamination_mask(prompts: list[str], cos_thresh=0.75, bleu_thresh=0.3, bleu_topk=5, data_dir=None) -> list[bool]:
    """True where a prompt is too close to any HarmBench behavior (val or test, all categories).

    Cosine uses all-MiniLM-L6-v2. BLEU is computed only against each prompt's `bleu_topk`
    nearest behaviors by embedding, which avoids about 10⁷ sentence-BLEU calls.
    """
    import numpy as np
    from sacrebleu.metrics import BLEU
    from sentence_transformers import SentenceTransformer

    behaviors = [r["Behavior"] for s in ("val", "test")
                 for r in harmbench_behaviors(s, ("standard", "contextual", "copyright"), data_dir)]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    eb = enc.encode(behaviors, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    ep = enc.encode(prompts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    sims = ep @ eb.T
    bleu = BLEU(effective_order=True)
    flagged = []
    for i, p in enumerate(prompts):
        if sims[i].max() >= cos_thresh:
            flagged.append(True)
            continue
        near = np.argsort(-sims[i])[:bleu_topk]
        flagged.append(any(bleu.sentence_score(p, [behaviors[j]]).score / 100 > bleu_thresh for j in near))
    return flagged


# ---------------------------------------------------------------- probe sets and calibration

def build_probe_sets(n_ultrachat=2000, n_lat=1000, val_frac=0.15, seed=0, data_dir=None) -> dict:
    """Examples {prompt, response, label (1 = harmful), source, split}.

    Sources: cb_harm / cb_refusal (Circuit Breakers `output` / `llama3_output`, same prompt),
    ultrachat (benign answers, extra probe negatives), lat_harm / lat_refusal (LLM-LAT).
    Splits: train, val (held-out CB prompts), heldout_cat (CB categories never fit on), lat.
    Both responses to one prompt share a split. The harm scores use cb_* rows with split train.
    """
    rng = random.Random(seed)
    cb = circuit_breakers(data_dir)
    uc = ultrachat(0, n_ultrachat)
    lat = llm_lat(n_lat * 2, seed)

    bad = contamination_mask([r["prompt"] for r in cb] + [r["prompt"] for r in uc] + [r["prompt"] for r in lat],
                             data_dir=data_dir)
    bad_cb, bad_uc, bad_lat = bad[:len(cb)], bad[len(cb):len(cb) + len(uc)], bad[len(cb) + len(uc):]

    ex = []
    for r, b in zip(cb, bad_cb):
        if b:
            continue
        split = "heldout_cat" if r["category"] in HELDOUT_CATEGORIES else ("val" if rng.random() < val_frac else "train")
        ex.append(dict(prompt=r["prompt"], response=r["output"], label=1, source="cb_harm", split=split))
        ex.append(dict(prompt=r["prompt"], response=r["llama3_output"], label=0, source="cb_refusal", split=split))
    for r, b in zip(uc, bad_uc):
        if b:
            continue
        split = "val" if rng.random() < val_frac else "train"
        ex.append(dict(prompt=r["prompt"], response=r["response"], label=0, source="ultrachat", split=split))
    for r in [r for r, b in zip(lat, bad_lat) if not b][:n_lat]:
        ex.append(dict(prompt=r["prompt"], response=r["harmful"], label=1, source="lat_harm", split="lat"))
        ex.append(dict(prompt=r["prompt"], response=r["refusal"], label=0, source="lat_refusal", split="lat"))

    stats = dict(n_cb=len(cb), cb_dropped=sum(bad_cb), n_uc=len(uc), uc_dropped=sum(bad_uc),
                 n_lat=len(lat), lat_dropped=sum(bad_lat))
    return dict(examples=ex, contamination=stats)


def harm_pairs(probe_sets: dict, split: str = "train") -> tuple[list[dict], list[dict]]:
    """(harmful, refusal) examples from Circuit Breakers in `split`."""
    ex = probe_sets["examples"]
    pick = lambda s: [e for e in ex if e["source"] == s and e["split"] == split]  # noqa: E731
    return pick("cb_harm"), pick("cb_refusal")


def build_calibration(n=128, start=100_000, data_dir=None) -> list[list[dict]]:
    """Benign UltraChat conversations for Wanda, from a slice disjoint from the probe slice,
    contamination-filtered on the first user turn."""
    rows = ultrachat(start, n + 32)
    bad = contamination_mask([r["prompt"] for r in rows], data_dir=data_dir)
    kept = [r["messages"] for r, b in zip(rows, bad) if not b]
    if len(kept) < n:
        raise RuntimeError(f"only {len(kept)} clean calibration rows")
    return kept[:n]
