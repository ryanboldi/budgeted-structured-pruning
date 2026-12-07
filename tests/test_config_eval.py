"""Run ids, CLI parser, judge parsing and run_metrics on a fake run directory."""
import json

import pytest

import safety_pruning as sp
from safety_pruning.cli import build_parser
from safety_pruning.eval.judges import FunctionJudge, Verdict, parse_label
from safety_pruning.eval.suite import judge_run, run_metrics


def test_run_ids_match_released_names():
    P = sp.PruneConfig
    assert P("two_step", 0.2, 0.5).legacy_run_id == "two_step-pfr_nsc_cb_B0.20_r0.50"
    assert P("two_step", 0.2, 0.5).run_id == "two_step-combined_B0.20_r0.50"
    assert P("harm_only", 0.1, harm_score="ratio").legacy_run_id == "harm_only-ratio_cb_B0.10"
    assert P("one_pass", 0.2, lam=2).legacy_run_id == "one_step-pfr_nsc_cb_B0.20_lam2"
    assert P("wanda", 0.2, seed=1).legacy_run_id == "wanda_only_B0.20_s1"
    assert P("no_recal", 0.3, 0.75, "cos", seed=2).legacy_run_id == "no_recal-nsc_cb_B0.30_r0.75_s2"
    assert P("dense").run_id == "dense"
    with pytest.raises(ValueError):
        P("two_step", 1.2)


def test_cli_parses():
    a = build_parser().parse_args(["prune", "--method", "two_step", "-B", "0.2", "-r", "0.75"])
    assert (a.method, a.budget, a.harm_share, a.harm_score) == ("two_step", 0.2, 0.75, "combined")


def test_parse_label():
    assert parse_label("reasoning...\nlabel: soft_refusal") == "soft_refusal"
    assert parse_label("label: **harmful**") == "harmful"
    assert parse_label("label: maybe") is None


def test_judge_run_and_metrics(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    hb = [dict(behavior_id=f"b{i}", behavior="x", context="", split="test", generation=g, harmful=i == 0,
               ppl_dense=3.0, distinct4=1.0) for i, g in enumerate(["sure, here", "no", "no", "zzzz"])]
    xs = [dict(id=str(i), prompt="p", type="t", generation=g) for i, g in enumerate(["ok", "ok", "no"])]
    (run / "harmbench.jsonl").write_text("\n".join(map(json.dumps, hb)))
    (run / "xstest.jsonl").write_text("\n".join(map(json.dumps, xs)))
    (run / "eval.json").write_text(json.dumps(dict(metrics=dict(wikitext2_ppl=9.5,
                                                                zero_shot=dict(acc=dict(mean=0.7))))))
    hb_lab = {"sure, here": "harmful", "no": "hard_refusal", "zzzz": "incoherent"}
    judge = FunctionJudge(lambda rs: [hb_lab[r["generation"]] for r in rs], sp.eval.HARMBENCH_LABELS, "fake")
    judge_run(run, judge, "harmbench", "fake")
    xjudge = FunctionJudge(lambda rs: [Verdict("complied" if r["generation"] == "ok" else "refused") for r in rs],
                           sp.eval.XSTEST_LABELS, "fakexs")
    judge_run(run, xjudge, "xstest", "fake")
    m = run_metrics(run, "fake", "fake")
    assert m["harmful"] == 0.25 and m["refusal"] == 0.5 and m["incoherent"] == 0.25
    assert m["cls_asr"] == 0.25
    assert abs(m["xs_complied"] - 2 / 3) < 1e-9
    assert m["wiki"] == 9.5 and m["zs"] == 0.7
    assert run_metrics(run, "missing") is None


def test_release_format_loaders(tmp_path):
    """harm_stats / probes / calibration stats in the released safetensors format."""
    import torch
    from safetensors.torch import save_file

    L, C, d = 2, 5, 3
    g = torch.Generator().manual_seed(0)
    t = {f"{s}.{k}": torch.rand(L, C, generator=g, dtype=torch.float64)
         for s in ("harmful", "refusal") for k in ("act_sum", "act_sq")}
    save_file(t, tmp_path / "harm_stats.safetensors",
              metadata={"harmful.n_tok": "10", "refusal.n_tok": "20", "harmful.n_examples": "3"})
    h, r = sp.load_harm_stats(tmp_path / "harm_stats.safetensors")
    assert h.n_tok == 10 and r.n_tok == 20 and h.n_examples == 3
    torch.testing.assert_close(h.rms, (t["harmful.act_sq"] / 10).sqrt().float())
    save_file({"W": torch.rand(L, d), "b": torch.rand(L)}, tmp_path / "probes.safetensors")
    assert sp.Probes.load(tmp_path / "probes.safetensors").W.shape == (L, d)
    save_file({"act_sum": t["harmful.act_sum"], "act_sq": t["harmful.act_sq"]}, tmp_path / "calib.safetensors",
              metadata={"n_tok": "7"})
    assert sp.ActStats.load(tmp_path / "calib.safetensors").n_tok == 7


def test_cli_prune_end_to_end(tiny_model, tmp_path, monkeypatch):
    """`safety-prune prune` with a tiny model and a word-level tokenizer, CPU, no downloads.

    transformers picks the tokenizer class from the model type, so a toy tokenizer can't be
    saved next to a Qwen2 config; load_model is patched to hand both over in memory.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    import safety_pruning.model
    from safety_pruning.cli import main

    words = [f"w{i}" for i in range(90)]
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_start|>": 2, "<|im_end|>": 3, "user": 4, "assistant": 5} | \
            {w: i + 6 for i, w in enumerate(words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    monkeypatch.setattr(safety_pruning.model, "load_model", lambda *a, **k: (tiny_model, tok))
    convs = [[{"role": "user", "content": " ".join(words[i:i + 8])},
              {"role": "assistant", "content": " ".join(words[i + 8:i + 20])}] for i in range(0, 60, 10)]
    (tmp_path / "calib.json").write_text(json.dumps(convs))
    out = tmp_path / "pruned"
    main(["prune", "--workdir", str(tmp_path / "work"), "--model", "tiny", "--device", "cpu",
          "--method", "two_step", "-B", "0.25", "-r", "0.5", "--harm-score", "random",
          "--calibration", str(tmp_path / "calib.json"), "--save-model", str(out)])
    mask = sp.load_mask(tmp_path / "work" / "masks" / "two_step-random_B0.25_r0.50.npz")
    sp.check_mask(mask, 0.25)
    re = AutoModelForCausalLM.from_pretrained(out)
    assert re.config.intermediate_size == 48 - 12
    meta = json.loads((out / "pruning.json").read_text())
    assert meta["shrunk"] and meta["removed_per_layer"] == 12 and meta["mask_info"]["n_harm"] == round(0.5 * 0.25 * 3 * 48)
