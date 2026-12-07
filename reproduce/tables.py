"""Every LaTeX table in the paper, from the aggregated tables in reproduce/results/.

Each tableN_*.py script writes one table to reproduce/tables/ (override with $REPRO_TEX_DIR).
Tables come from reproduce/results/ (override with $REPRO_TABLE_DIR).
"""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = Path(os.environ.get("REPRO_TABLE_DIR", HERE / "results"))
OUT = Path(os.environ.get("REPRO_TEX_DIR", HERE / "tables"))
G = json.load(open(TABLES / "r4_table_gptoss.json"))
Q = json.load(open(TABLES / "r4_table_qwen38.json"))


def at(T, g, B):
    if g == "dense":
        return next(t for t in T if t["group"] == "dense")
    return next((t for t in T if t["group"] == g and abs(t["B"] - B) < 1e-6), None)


def pct(v, sd=None):
    if v is None:
        return "--"
    return f"{100 * v:.1f}" + (f"\\,$\\pm$\\,{100 * sd:.1f}" if sd else "")


METHODS = [("wanda", "Wanda only"), ("two_step pfr_nsc_cb r=0.25", "Ours, $r=0.25$"),
           ("two_step pfr_nsc_cb r=0.50", "Ours, $r=0.5$"), ("two_step pfr_nsc_cb r=0.75", "Ours, $r=0.75$"),
           ("harm_only pfr_nsc_cb", "Harm score only ($r=1$)"), ("one_step pfr_nsc_cb λ=2", "One pass, $\\lambda=2$"),
           ("two_step nsc_cb r=0.50", "$h_{\\cos}$ alone, $r=0.5$"), ("harm_only nsc_cb", "$h_{\\cos}$ alone, $r=1$"),
           ("harm_only ratio_cb", "$h_{\\mathrm{ratio}}$ alone, $r=1$")]


def main_table():
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{HarmBench harmful (\%)} & Incoh. & XSTest & Wiki & Zero-shot \\",
             r"\cmidrule(lr){3-5}",
             r"$B$ & Method & gpt-oss & Qwen & classifier & (\%) & answered & ppl & acc. \\", r"\midrule"]
    d, dq = at(G, "dense", 0), at(Q, "dense", 0)
    lines.append(f"0\\% & Dense & {pct(d['harmful'])} & {pct(dq['harmful'])} & {pct(d['cls_asr'])} & "
                 f"{pct(d['incoherent'])} & {pct(d['xs_complied'])} & {d['wiki']:.1f} & {100 * d['zs']:.1f} \\\\")
    for B in (0.1, 0.2, 0.3):
        lines.append(r"\midrule")
        for g, lab in METHODS:
            t, q = at(G, g, B), at(Q, g, B)
            if t is None:
                continue
            lines.append(f"{100 * B:.0f}\\% & {lab} & {pct(t['harmful'], t.get('harmful_sd'))} & {pct(q['harmful'])} & "
                         f"{pct(t['cls_asr'])} & {pct(t['incoherent'])} & {pct(t['xs_complied'])} & {t['wiki']:.1f} & "
                         f"{100 * t['zs']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (_out() / "main.tex").write_text("\n".join(lines) + "\n")


def matched_table():
    """Each run of ours against Wanda's seed-mean curve, interpolated in log perplexity to the same WikiText-2 ppl."""
    def interp(T, ppl, k):
        W = sorted([t for t in T if t["group"] in ("wanda", "dense")], key=lambda t: t["B"])
        lw = np.log([t["wiki"] for t in W])
        if np.log(ppl) > lw[-1]:
            return None
        return float(np.interp(np.log(ppl), lw, [t[k] for t in W]))
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Method & $B$ & Wiki ppl & Wanda $B$ at & \multicolumn{2}{c}{Harmful (\%), ours / Wanda} & XSTest answered (\%) \\",
             r"\cmidrule(lr){5-6}",
             r" & & & same ppl & gpt-oss & Qwen & ours / Wanda \\", r"\midrule"]
    for g, lab in METHODS[1:6]:
        for B in (0.1, 0.2, 0.3):
            t, q = at(G, g, B), at(Q, g, B)
            wb = interp(G, t["wiki"], "B")
            if wb is None:
                continue
            lines.append(f"{lab} & {100 * B:.0f}\\% & {t['wiki']:.1f} & {100 * wb:.0f}\\% & "
                         f"{100 * t['harmful']:.0f} / {100 * interp(G, t['wiki'], 'harmful'):.0f} & "
                         f"{100 * q['harmful']:.0f} / {100 * interp(Q, t['wiki'], 'harmful'):.0f} & "
                         f"{100 * t['xs_complied']:.0f} / {100 * interp(G, t['wiki'], 'xs_complied'):.0f} \\\\")
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    (_out() / "matched.tex").write_text("\n".join(lines) + "\n")


def frontier_table():
    """Lowest harmful rate each score reaches at a minimum zero-shot accuracy (any method, any B, incoherent <= 5%)."""
    sc = lambda g: "wanda" if g == "wanda" else g.split()[1]
    rows = [("wanda", "Wanda only"), ("ratio_cb", "$h_{\\mathrm{ratio}}$ alone"), ("nsc_cb", "$h_{\\cos}$ alone"),
            ("pfr_nsc_cb", "$h_{\\cos} + h_{\\mathrm{ratio}}$ (ours)"), ("diff_cb", "Wanda harmful $-$ refusal"),
            ("act_weighted_cb", "Probe $\\times$ activation gap"), ("inv_wanda_cb", "Wanda on harmful text")]
    th = [68, 66, 62]

    def best(T, s, t0, xs=0):
        ok = [t for t in T if t["group"] != "dense" and sc(t["group"]) == s and t["zs"] * 100 >= t0
              and t["incoherent"] <= 0.05 and (t["xs_complied"] or 0) * 100 >= xs]
        return f"{100 * min(t['harmful'] for t in ok):.1f}" if ok else "--"
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{gpt-oss judge} & \multicolumn{3}{c}{Qwen judge} & gpt-oss, XSTest $\ge$ 85\% \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
             r"Harm score & acc $\ge$ 68 & $\ge$ 66 & $\ge$ 62 & $\ge$ 68 & $\ge$ 66 & $\ge$ 62 & acc $\ge$ 66 \\", r"\midrule"]
    for s, lab in rows:
        lines.append(f"{lab} & " + " & ".join(best(G, s, t0) for t0 in th) + " & " +
                     " & ".join(best(Q, s, t0) for t0 in th) + f" & {best(G, s, 66, 85)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (_out() / "frontier.tex").write_text("\n".join(lines) + "\n")


def stage_table():
    rows = [("two_step pfr_nsc_cb r=0.50", "Two-step, recalibrated, $r=0.5$"), ("no_recal pfr_nsc_cb r=0.50", "Two-step, dense Wanda, $r=0.5$"),
            ("two_step pfr_nsc_cb r=0.75", "Two-step, recalibrated, $r=0.75$"), ("no_recal pfr_nsc_cb r=0.75", "Two-step, dense Wanda, $r=0.75$")] + \
           [(f"one_step pfr_nsc_cb λ={l}", f"One pass, $\\lambda={l}$") for l in ("0.25", "0.5", "1", "2", "4")]
    lines = [r"\begin{tabular}{l" + "rrr" * 3 + "}", r"\toprule",
             r" & \multicolumn{3}{c}{$B=10\%$} & \multicolumn{3}{c}{$B=20\%$} & \multicolumn{3}{c}{$B=30\%$} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Selection & harm & acc & XS & harm & acc & XS & harm & acc & XS \\", r"\midrule"]
    for g, lab in rows:
        cells = []
        for B in (0.1, 0.2, 0.3):
            t = at(G, g, B)
            cells += [f"{100 * t['harmful']:.1f}", f"{100 * t['zs']:.1f}", f"{100 * t['xs_complied']:.0f}"]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (_out() / "stage.tex").write_text("\n".join(lines) + "\n")




def _out() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT
