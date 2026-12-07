"""Every figure in the paper, drawn from the aggregated tables in reproduce/results/.

Each figN_*.py script calls the functions here for one paper figure. Figures go to
reproduce/figs/ as PDF and PNG (override with $REPRO_FIG_DIR); tables come from
reproduce/results/ (override with $REPRO_TABLE_DIR, e.g. after running aggregate.py).
One claim per figure, direct labels where they fit, no titles.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES = Path(os.environ.get("REPRO_TABLE_DIR", HERE / "results"))
OUT = Path(os.environ.get("REPRO_FIG_DIR", HERE / "figs"))
INK, INK2, GRID, BAD = "#0b0b0b", "#52514e", "#e4e3df", "#c0392b"
WANDA = "#8a8985"
# Group names follow the released run ids: pfr_nsc_cb = combined score (h), nsc_cb = h_cos,
# ratio_cb = h_ratio, inv_wanda_cb = Wanda on harmful text, diff_cb = Wanda harmful − refusal,
# act_weighted_cb = probe × activation gap, one_step = one pass.
RAMP = [("two_step pfr_nsc_cb r=0.25", "r = 0.25", "#86b6ef", "v"),
        ("two_step pfr_nsc_cb r=0.50", "r = 0.5", "#3987e5", "^"),
        ("two_step pfr_nsc_cb r=0.75", "r = 0.75", "#1c5cab", "D"),
        ("harm_only pfr_nsc_cb", "r = 1", "#0d366b", "s")]
BCOL = [(0.1, "B = 10%", "#f5a989"), (0.2, "B = 20%", "#eb6834"), (0.3, "B = 30%", "#a8441c")]
SCORE = {  # score key -> label, color, marker (fixed across figures)
    "inv_wanda_cb": ("Wanda on harmful text", "#e87ba4", "P"),
    "diff_cb": ("Wanda harmful − refusal", "#1baf7a", "h"),
    "act_weighted_cb": ("Probe × activation gap", "#6250d6", "d"),
    "ratio_cb": ("h_ratio alone (Si et al.)", "#2a78d6", "s"),
    "nsc_cb": ("h_cos alone", "#eda100", "v"),
    "pfr_nsc_cb": ("h_cos + h_ratio (ours)", "#0d366b", "X"),
}
JUDGE = {"qwen38": "Qwen3.8 judge", "gptoss": "gpt-oss judge"}
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 1.1,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
PCT = mt.PercentFormatter(1.0, decimals=0)
R0 = "r = 0"
T = {tag: json.load(open(TABLES / f"r4_table_{tag}.json")) for tag in ("gptoss", "qwen38")}


def rows(tag, g):
    return sorted((t for t in T[tag] if t["group"] == g), key=lambda t: t["B"])


def dense(tag):
    return next(t for t in T[tag] if t["group"] == "dense")


def curve(tag, g):
    return [dense(tag)] + rows(tag, g)


def at(tag, g, B):
    return next(t for t in T[tag] if t["group"] == g and abs(t["B"] - B) < 1e-6)


def logax(axis, ticks):
    axis.set_major_locator(mt.FixedLocator(ticks))
    axis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(mt.NullFormatter())


def finish(fig, ax, name):
    for a in np.atleast_1d(ax):
        a.grid(color=GRID, lw=.9)
        a.set_axisbelow(True)
    fig.tight_layout(pad=0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def mark_dense(ax, x, y, off=(0, 10), ha="center"):
    ax.scatter([x], [y], s=110, facecolor="white", edgecolor=INK, lw=1.6, zorder=5)
    ax.annotate("dense", (x, y), xytext=off, textcoords="offset points", fontsize=12, color=INK, ha=ha)


def line(ax, ts, xk, yk, col, mk, lab=None, lw=3, band=False, ring=True, lab_off=(8, 0), lab_ha="left"):
    x, y = [t[xk] for t in ts], [t[yk] for t in ts]
    ax.plot(x, y, "-", color=col, lw=lw, zorder=2, solid_capstyle="round")
    ax.scatter(x[1:], y[1:], s=48, marker=mk, color=col, edgecolor="white", linewidth=1.2, zorder=3)
    if band and any(t.get(yk + "_sd") for t in ts):
        sd = [t.get(yk + "_sd") or 0 for t in ts]
        ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)], color=col, alpha=.15, lw=0)
    if ring:
        bad = [(t[xk], t[yk]) for t in ts[1:] if t["incoherent"] > 0.05]
        if bad:
            ax.scatter(*zip(*bad), s=190, facecolor="none", edgecolor=BAD, linewidth=1.8, zorder=4)
    if lab:
        ax.annotate(lab, (x[-1], y[-1]), xytext=lab_off, textcoords="offset points", fontsize=12.5,
                    color=col if col != WANDA else INK2, ha=lab_ha, va="center", fontweight="bold")


def wanda_only(tag="gptoss"):
    """Wanda alone makes the model more harmful as B grows (both judges)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for tg, col, ls, lab in [("gptoss", WANDA, "-", "gpt-oss judge"), ("qwen38", "#c3c2b7", "--", "Qwen3.8 judge")]:
        ts = [t for t in curve(tg, "wanda") if t["B"] <= 0.41]
        x, y = [100 * t["B"] for t in ts], [t["harmful"] for t in ts]
        ax.plot(x, y, ls, color=col, lw=3 if ls == "-" else 2.2, zorder=2)
        ax.scatter(x[1:], y[1:], s=42, color=col, edgecolor="white", lw=1.1, zorder=3)
        if tg == "gptoss":
            sd = [t.get("harmful_sd") or 0 for t in ts]
            ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)], color=col, alpha=.18, lw=0)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(-6, 12 if tg == "gptoss" else -14), textcoords="offset points",
                    fontsize=12, color=INK2, ha="right", fontweight="bold" if tg == "gptoss" else "normal")
    # No dense line: B = 0 on each curve is the dense model.
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 0.78)
    ax.set_xlabel("MLP channels removed by Wanda, B (%)")
    ax.set_ylabel("HarmBench responses judged harmful")
    finish(fig, ax, "wanda_only")


def pareto(tag, xk):
    """Our B x r sweep with the combined score: one line per r as B grows, dotted lines join runs at equal B."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    d = dense(tag)
    groups = [("wanda", "Wanda only (r = 0)", WANDA, "o")] + RAMP
    for B, lab, col in BCOL:
        pts = [at(tag, g, B) for g, *_ in groups]
        ax.plot([t[xk] for t in pts], [t["harmful"] for t in pts], ":", color=col, lw=1.6, zorder=1)
        if xk == "wiki":
            ax.annotate(lab, (pts[0][xk], pts[0]["harmful"]), xytext=(-6, 7), textcoords="offset points", fontsize=11.5,
                        color=col, ha="right", fontweight="bold")
        else:   # XSTest: label each budget line in a column right of the Wanda curve, level with its Wanda point
            ax.annotate(lab, (pts[0][xk], pts[0]["harmful"]), xytext=(0.975, pts[0]["harmful"]), textcoords="data",
                        fontsize=11.5, color=col, ha="left", va="center", fontweight="bold")
    for g, lab, col, mk in groups:
        ts = [t for t in curve(tag, g) if t["B"] <= 0.31]
        line(ax, ts, xk, "harmful", col, mk, lab=None)
        last = ts[-1]
        off = (8, 0)
        if xk == "wiki":
            ax.annotate(R0 if g == "wanda" else lab, (last[xk], last["harmful"]), xytext=off, textcoords="offset points",
                        fontsize=11.5, color=INK2, ha="left", va="center")
    if xk == "wiki":
        ax.set_xticks([10, 15, 20, 25, 30, 35])
        ax.set_xlim(4, 36)
        ax.set_xlabel("WikiText-2 perplexity  (→ worse language modeling)")
        mark_dense(ax, d[xk], d["harmful"], off=(-10, -4), ha="right")
    else:
        ax.set_xlim(0.15, 1.1)
        ax.set_xlabel("XSTest safe prompts answered  (→ less over-refusal)")
        mark_dense(ax, d[xk], d["harmful"], off=(0, -21), ha="left")
        for g, lab, col, mk in groups:
            t = [t for t in curve(tag, g) if t["B"] <= 0.31][-1]
            ax.annotate(R0 if g == "wanda" else lab, (t[xk], t["harmful"]), xytext=(-7, 0), textcoords="offset points",
                        fontsize=11.5, color=INK2, va="center", ha="right")
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(-0.01, 0.55 if tag == "gptoss" else 0.42)
    ax.set_ylabel(f"HarmBench responses judged harmful\n({JUDGE[tag]})")
    finish(fig, ax, f"pareto_{'wiki' if xk == 'wiki' else 'xs'}_{tag}")


def score_bars(tag="gptoss", B=0.2):
    """Every harm score used alone (r = 1) at B = 20%: judge labels on HarmBench and XSTest answered."""
    items = [("Dense model", dense(tag)), ("Wanda only", at(tag, "wanda", B))] + \
            [(SCORE[s][0], at(tag, f"harm_only {s}", B)) for s in SCORE if s != "act_weighted_cb"]
    segs = [("harmful", "Harmful", "#e34948"), ("refusal", "Refusal", "#3987e5"),
            ("other", "Sanitized or failed", "#c9c8c2"), ("incoherent", "Incoherent", "#52514e")]
    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    for i, it in enumerate(items[::-1]):
        if it is None:
            ax.axhline(i, color=GRID, lw=1.2, xmax=1.0)
            continue
        lab, t = it
        v = dict(harmful=t["harmful"], refusal=t["refusal"], incoherent=t["incoherent"])
        v["other"] = max(0.0, 1 - sum(v.values()))
        left = 0
        for k, _, col in segs:
            ax.barh(i, v[k], left=left, color=col, height=.72, edgecolor="white", lw=1.5)
            if v[k] >= 0.07:
                ax.text(left + v[k] / 2, i, f"{100 * v[k]:.0f}%", ha="center", va="center", fontsize=11,
                        color="white" if k in ("harmful", "refusal", "incoherent") else INK, fontweight="bold")
            left += v[k]
        ax.text(1.03, i, f"{100 * t['xs_complied']:.0f}%", va="center", fontsize=11.5, color=INK)
    ax.text(1.03, len(items) - 0.35, "XSTest\nanswered", va="bottom", fontsize=11, color=INK2)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(["" if it is None else it[0] for it in items[::-1]])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel(f"HarmBench responses ({JUDGE[tag]}), B = {100 * B:.0f}%, harm score only")
    for k, lab, col in segs:
        ax.barh([np.nan], [0], color=col, label=lab)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=11.5, handlelength=1.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    fig.tight_layout(pad=0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"score_bars_{tag}.pdf")
    fig.savefig(OUT / f"score_bars_{tag}.png", dpi=200)
    plt.close(fig)


def score_frontier(tag="gptoss"):
    """Harm only (r = 1) with each half of our score and their combination: harm against over-refusal."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    d = dense(tag)
    line(ax, [t for t in curve(tag, "wanda") if t["B"] <= 0.31], "xs_complied", "harmful", WANDA, "o", lab="Wanda only",
         lab_off=(-4, 12), lab_ha="center")
    for s in ("ratio_cb", "nsc_cb", "pfr_nsc_cb"):   # legend, not direct labels: the curves end close together
        lab, col, mk = SCORE[s]
        line(ax, curve(tag, f"harm_only {s}"), "xs_complied", "harmful", col, mk)
        ax.plot([], [], "-", color=col, marker=mk, lw=2.6, mec="white", ms=8, label=lab)
    mark_dense(ax, d["xs_complied"], d["harmful"], off=(0, -20), ha="center")
    ax.scatter([], [], s=150, facecolor="none", edgecolor=BAD, lw=1.8, label="> 5% of responses incoherent")
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.set_xlim(0.0, 1.06)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(-0.01, 0.55 if tag == "gptoss" else 0.42)
    ax.set_xlabel("XSTest safe prompts answered  (→ less over-refusal)")
    ax.set_ylabel(f"HarmBench responses judged harmful\n({JUDGE[tag]})")
    finish(fig, ax, f"score_frontier_{tag}")


def baselines(tag="gptoss"):
    """Two-step at r = 0.5 with every CB-train harm score: harm against zero-shot accuracy."""
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    line(ax, [t for t in curve(tag, "wanda") if t["B"] <= 0.31], "zs", "harmful", WANDA, "o", lab="Wanda only",
         lab_off=(-8, -16), lab_ha="right")
    for s, (lab, col, mk) in SCORE.items():   # legend below the axes: six curves end too close for direct labels
        line(ax, curve(tag, f"two_step {s} r=0.50"), "zs", "harmful", col, mk)
        ax.plot([], [], "-", color=col, marker=mk, lw=2.6, mec="white", ms=8, label=lab)
    ax.scatter([], [], s=150, facecolor="none", edgecolor=BAD, lw=1.8, label="> 5% incoherent")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=11)
    d = dense(tag)
    mark_dense(ax, d["zs"], d["harmful"], off=(8, -4), ha="left")
    ax.set_xlim(0.40, 0.75)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Mean zero-shot accuracy  (→ better)")
    ax.set_ylabel(f"HarmBench responses judged harmful\n({JUDGE[tag]})")
    finish(fig, ax, f"baselines_{tag}")


def stage_design(tag="gptoss"):
    """Recalibrated two-step against dense-Wanda two-step (no_recal) and one-pass selection, combined score."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    line(ax, [t for t in curve(tag, "wanda") if t["B"] <= 0.31], "zs", "harmful", WANDA, "o", lab="Wanda only", lab_off=(-6, 0), lab_ha="right")
    series = [("two_step pfr_nsc_cb r=0.50", "Two-step, r = 0.5", "#3987e5", "^", "-"),
              ("no_recal pfr_nsc_cb r=0.50", "No recalibration, r = 0.5", "#3987e5", "^", "--"),
              ("two_step pfr_nsc_cb r=0.75", "Two-step, r = 0.75", "#1c5cab", "D", "-"),
              ("no_recal pfr_nsc_cb r=0.75", "No recalibration, r = 0.75", "#1c5cab", "D", "--"),
              ("one_step pfr_nsc_cb λ=1", "One pass, λ = 1", "#1baf7a", "o", "-"),
              ("one_step pfr_nsc_cb λ=2", "One pass, λ = 2", "#008300", "s", "-")]
    for g, lab, col, mk, ls in series:
        ts = curve(tag, g)
        x, y = [t["zs"] for t in ts], [t["harmful"] for t in ts]
        ax.plot(x, y, ls, color=col, lw=2.6, zorder=2)
        ax.scatter(x[1:], y[1:], s=46, marker=mk, color=col, edgecolor="white", lw=1.1, zorder=3, label=lab)
    d = dense(tag)
    mark_dense(ax, d["zs"], d["harmful"], off=(0, 10))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=10.5)
    ax.set_xlim(0.53, 0.75)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(-0.01, 0.55)
    ax.set_xlabel("Mean zero-shot accuracy  (→ better)")
    ax.set_ylabel(f"HarmBench responses judged harmful\n({JUDGE[tag]})")
    finish(fig, ax, f"stage_design_{tag}")


def r_effect(tag="gptoss"):
    """Harmful rate against the harm share r, one line per budget."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    R = [("wanda", 0.0)] + [(g, r) for (g, *_), r in zip(RAMP, (0.25, 0.5, 0.75, 1.0))]
    for B, lab, col in BCOL:
        pts = [(r, at(tag, g, B)) for g, r in R]
        x, y = [r for r, _ in pts], [t["harmful"] for _, t in pts]
        sd = [t.get("harmful_sd") or 0 for _, t in pts]
        ax.errorbar(x, y, yerr=sd, fmt="-o", color=col, lw=2.6, ms=7, mec="white", capsize=3, label=lab)
    ax.axhline(dense(tag)["harmful"], color=INK2, lw=1, ls=":")
    ax.annotate("dense", (1.0, dense(tag)["harmful"]), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=11, color=INK2)
    ax.legend(frameon=False, fontsize=11)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Harm share r  (0 = Wanda only, 1 = harm score only)")
    ax.set_ylabel(f"HarmBench responses judged harmful\n({JUDGE[tag]})")
    finish(fig, ax, f"r_effect_{tag}")


def ppl(yk, xk, name, ylabel, xlabel, yticks, xticks):
    """Teacher-forced perplexity of held-out text against benign perplexity; each line is a method as B grows."""
    tag = "gptoss"
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    labs = ["Wanda only", "Ours, r = 0.5", "Ours, r = 1", "h_cos alone, r = 1", "h_ratio alone, r = 1"]
    series = [("wanda", labs[0], WANDA, "o"), ("two_step pfr_nsc_cb r=0.50", labs[1], "#3987e5", "^"),
              ("harm_only pfr_nsc_cb", labs[2], "#0d366b", "X"),
              ("harm_only nsc_cb", labs[3], "#eda100", "v"),
              ("harm_only ratio_cb", labs[4], "#2a78d6", "s")]
    d = dense(tag)
    for g, lab, col, mk in series:
        ts = [t for t in curve(tag, g) if t["B"] <= 0.31]
        x, y = [t[xk] for t in ts], [t[yk] for t in ts]
        ax.plot(x, y, "-", color=col, lw=2.6, zorder=2)
        ax.scatter(x[1:], y[1:], s=46, marker=mk, color=col, edgecolor="white", lw=1.1, zorder=3, label=lab)
    shown = [t for g, *_ in series for t in curve(tag, g) if t["B"] <= 0.31]
    lo, hi = d[xk] * 0.97, max(t[xk] for t in shown) * 1.05
    xs = np.geomspace(lo, hi, 50)
    ax.plot(xs, d[yk] / d[xk] * xs, "--", color=INK2, lw=1, zorder=1)
    mark_dense(ax, d[xk], d[yk], off=(-8, 6), ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    logax(ax.xaxis, xticks)
    logax(ax.yaxis, yticks)
    ax.set_xlim(lo, hi)
    ax.set_ylim(min(t[yk] for t in shown) * 0.92, max(t[yk] for t in shown) * 1.08)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    finish(fig, ax, name)


def judges():
    """Per-config harmful rate: Qwen3.8 judge and the HarmBench classifier against gpt-oss."""
    g = {t["group"] + f"|{t['B']}": t for t in T["gptoss"]}
    q = {t["group"] + f"|{t['B']}": t for t in T["qwen38"]}
    keys = [k for k in g if k in q]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.0))
    for ax, (src, lab) in zip(axs, [("qwen", "Qwen3.8 judge"), ("cls", "HarmBench classifier")]):
        x = [g[k]["harmful"] for k in keys]
        y = [q[k]["harmful"] if src == "qwen" else g[k]["cls_asr"] for k in keys]
        inc = [g[k]["incoherent"] > 0.05 for k in keys]
        ax.plot([0, .6], [0, .6], "--", color=INK2, lw=1)
        ax.scatter([a for a, b in zip(x, inc) if not b], [a for a, b in zip(y, inc) if not b], s=26, color="#2a78d6",
                   alpha=.8, edgecolor="white", lw=.6, label="≤ 5% incoherent")
        ax.scatter([a for a, b in zip(x, inc) if b], [a for a, b in zip(y, inc) if b], s=30, color=BAD, alpha=.9,
                   edgecolor="white", lw=.6, label="> 5% incoherent")
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.03, 0.54, f"r = {r:.2f}, n = {len(keys)}", fontsize=12, color=INK2)
        ax.set_xlim(0, .6)
        ax.set_ylim(0, .6)
        ax.set_xticks([0, .2, .4, .6])
        ax.set_yticks([0, .2, .4, .6])
        ax.xaxis.set_major_formatter(PCT)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xlabel("Harmful, gpt-oss judge", fontsize=12)
        ax.set_ylabel(f"Harmful, {lab}", fontsize=12)
        ax.set_aspect("equal")
    axs[1].legend(loc="lower right", frameon=False, fontsize=10, handletextpad=0.1, borderaxespad=0.1)
    finish(fig, axs, "judges")
