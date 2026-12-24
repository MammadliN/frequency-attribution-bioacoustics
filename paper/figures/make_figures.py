#!/usr/bin/env python
"""Figures of the paper and of Online Resource 1 from stored result tables (only quantiles and ECDFs are computed here).
Arial, 8-9 pt at final size, 84 or 174 mm wide, fonts embedded; PDF, EPS and a PNG preview per figure.

The tables are in paper/figures/data/. collect_data.py writes the same tables from the outputs of a new run; give its
folder as --data.

  python paper/figures/make_figures.py --out figures [--data DIR] [name ...]

names: concept (Fig. 1), context (Fig. 2), agreement (Fig. 3), split (Fig. 4), steps (Fig. 5),
cancel (Fig. S1).
The spectrograms of Fig. 1 carry the high band of an archive recording and are not part of the repository; concept needs
example_ex00.npz, written by paper/analysis/example_spectra.py."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
D, OUT = HERE / "data", Path(os.environ.get("AUDIT_PAPER_OUT", ".")) / "figures"      # changed by --data / --out
MM = 1 / 25.4
W1, W2 = 84 * MM, 174 * MM
# One meaning per colour in both papers; marker, fill and line style repeat it, so every figure also reads in b/w print.
U, M = "#B2452F", "#1F3F66"             # training arms: brick, circle, solid line (unfiltered); navy, square, dashed line (band-matched)
SRC, EXPL = "#B5802A", "#3B6B4C"        # ochre: archive audio and its high band; dark green: masking estimate
INK, MID, FILL, GRID = "#26282C", "#80848A", "#CBCED2", "#DEE0E2"     # anthracite: field audio, differences between arms, text; greys: context
DASH = (0, (4, 2))
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "axes.unicode_minus": True,
    "hatch.linewidth": 0.5})
MODELS = [("birdnet", "BirdNET"), ("perch2n", "Perch 2.0"), ("perch_ft_partial", "Perch, partial FT"), ("perch_ft_full", "Perch, full FT")]
EB = dict(fmt="none", elinewidth=1.0, capsize=2, capthick=0.8)


def letter(ax, s, dx=-0.02, dy=3, x=None):
    ax.annotate(s, (0 if x is None else x, 1), xycoords="axes fraction", xytext=(dx * 100, dy), textcoords="offset points",
                fontsize=9, fontweight="bold", ha="left", va="bottom", annotation_clip=False)


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(folder / f"{name}.{ext}", **({"dpi": 200} if ext == "png" else {}))
    plt.close(fig)
    print(name)


def point(ax, x, y, lo, hi, c, mk, ms=4.6, **k):
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], ecolor=c, zorder=2, **EB)
    ax.plot(x, y, mk, color=c, ms=ms, mec=c, zorder=3, **k)


def concept():
    """Fig. 1: the three comparisons on the spectrogram of one modified recording, the training contrast and the numbers of inputs. The masks are drawn for illustration."""
    HT = 101; fig = plt.figure(figsize=(W2, HT * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 174), ylim=(0, HT)); ax.axis("off")
    T = lambda x, y, s, **q: ax.text(x, y, s, **{**dict(fontsize=8.5, ha="left", va="center"), **q})
    z = np.load(D / "example_ex00.npz"); f = z["f"] / 1000; k = f <= 16; S = {n: z[n][k].astype(float) for n in ("rec", "mod")}; ref = np.percentile(S["mod"], 99.9)
    ed = np.r_[np.arange(0, 10.01, .5), np.arange(10.5, 15.51, .5), 16.0]; assert len(ed) == 33                                   # the 32 bands of the regression
    rng = np.random.default_rng(3); m1 = rng.random(32) < .5; full, low = np.ones(32, bool), np.r_[np.ones(20, bool), np.zeros(12, bool)]
    w, h = 14.0, 17.5; cut = h * 10 / 16
    def panel(x, y, n, keep, frame=None):
        q = fig.add_axes([x / 174, y / HT, w / 174, h / HT]); q.imshow(S[n] - ref, origin="lower", aspect="auto", cmap="gray_r", vmin=-75, vmax=-5, extent=[0, 6, 0, 16], interpolation="antialiased", rasterized=True)
        for j in np.flatnonzero(~keep): q.add_patch(Rectangle((0, ed[j]), 6, ed[j + 1] - ed[j], fc="white", ec="none", zorder=2))
        q.set(xlim=(0, 6), ylim=(0, 16), xticks=[], yticks=[])
        for s in q.spines.values(): s.set(visible=True, lw=.6)
        q.plot([0, 6], [10, 10], color=SRC, lw=.9, ls=DASH if frame is None else "-", zorder=3)
        if frame: ax.add_patch(Rectangle((x, y + cut), w, h - cut, fc="none", ec=SRC, lw=1.6, ls=frame, zorder=6)); q.set_zorder(-1)
    def arrow(x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=.8, color=INK, shrinkA=0, shrinkB=0))
    ax.patch.set_visible(False); ax.set_zorder(5)
    T(1, HT - 3, "a", fontsize=9, fontweight="bold")
    rows = [(78.5, "F", "Masking", MASK, "Contribution of $H$ estimated\nfrom 500 versions with\nrandom gaps"), (56, "A", "Removal", REM, "Drop in score when $H$ is\ntaken out of this recording"), (33.5, "I", "Introduction", INTRO, "Change in score when $H$ is\nadded to the field recording")]
    for y, q, name, (c, mk, mf), txt in rows:
        arrow(60.5, y + h / 2, 66, y + h / 2); T(70, y + h / 2, f"${q}$", fontsize=11, ha="center")
        ax.plot(76.5, y + h / 2 + 4.6, mk, color=c, mfc=mf, ms=5); T(79, y + h / 2 + 4.6, name, fontweight="bold"); T(75, y + h / 2 + 2.2, txt, fontsize=8, linespacing=1.15, va="top")
        ax.plot([10.6, 9.6, 9.6, 10.6], [y + cut + .3, y + cut + .3, y + h, y + h], color=SRC, lw=1.1); T(8.4, y + (cut + h) / 2, "$H$", ha="right"); T(10.8, y + cut - .4, "10 kHz", ha="right", va="top", fontsize=8); T(10.8, y, "0", ha="right", va="bottom", fontsize=8)
    y = rows[0][0]
    for i, m_ in enumerate((m1, ~m1, rng.random(32) < .5)): panel(12 + i * 15.2, y, "mod", m_)
    T(58.4, y + h / 2, "...", ha="center", fontsize=10)
    for (y, *_), a_, b_ in ((rows[1], ("mod", full, "-"), ("mod", low, (0, (2.5, 1.5)))), (rows[2], ("mod", full, "-"), ("rec", full, None))):
        panel(12, y, *a_); T(34.2, y + h / 2, "\u2212", ha="center", fontsize=12); panel(42.4, y, *b_); T(19, y - 2.3, "$x_i$", ha="center"); T(49.4, y - 2.3, "$x_i^{-H}$" if b_[0] == "mod" else "$r_i$", ha="center")
    # b: training contrast
    ax.plot([122.5] * 2, [31.5, HT - 1], color=GRID, lw=.8); T(126, HT - 3, "b", fontsize=9, fontweight="bold")
    cx = (134, 147, 164); T(cx[0], HT - 3, "$U$", ha="center", color=U, fontsize=9.5); T(cx[1], HT - 3, "$M$", ha="center", color=M, fontsize=9.5); T(cx[2], HT - 3, "$U-M$", ha="center", fontsize=9.5)
    for y, q, *_ in rows:
        y0 = y + h / 2 - 4.3
        for x, a, c, ls in ((cx[0], "U", U, "-"), (cx[1], "M", M, DASH)): ax.add_patch(Rectangle((x - 4.6, y0), 9.2, 8.6, fc="white", ec=c, lw=1.3, ls=ls)); T(x, y0 + 4.3, f"${q}_{a}$", ha="center")
        T((cx[0] + cx[1]) / 2, y0 + 4.3, "\u2212", ha="center", fontsize=9); T(154.2, y0 + 4.3, "=", ha="center", fontsize=9)
        ax.add_patch(Rectangle((cx[2] - 6, y0), 12, 8.6, fc="#ECEDEE", ec=INK, lw=1.1)); T(cx[2], y0 + 4.3, f"${q}$", ha="center", fontsize=9.5)
    # c: numbers of inputs
    ax.plot([0, 174], [27.6] * 2, color=GRID, lw=.8); T(1, 24.6, "c", fontsize=9, fontweight="bold")
    def box(x, w, y, h, big, small):
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK, lw=.8)); T(x + w / 2, y + h - 3.1, big, ha="center", fontweight="bold")
        T(x + w / 2, y + (h - 5) / 2 + .1, small, ha="center", fontsize=8, linespacing=1.12)
    box(6, 27, 5.5, 14, "250 recipients", "drawn from 510\nheld-out recordings")
    box(46, 31, 5.5, 14, "500 modified inputs", "bands from\n238 donor files"); arrow(33, 12.5, 46, 12.5); T(39.2, 15.2, "\u00d7 2", ha="center", fontsize=8)
    box(96, 76, 14.4, 11, "Species tracking", "500 inputs, 12 species with at least 20 matches")
    box(96, 76, .8, 11.4, "369 donor outputs", "donor's species, not annotated in the recipient\n(234 recipients, 195 donor files)")
    ax.plot([77, 86.5], [12.5] * 2, color=INK, lw=.8); ax.plot([86.5] * 2, [6.5, 20], color=INK, lw=.8); arrow(86.5, 20, 96, 20); arrow(86.5, 6.5, 96, 6.5)
    save(fig, OUT, "Fig1")


# marker styles of the three measures: (line colour, marker, marker face)
MASK, REM, INTRO = (EXPL, "o", EXPL), (INK, "s", "white"), (MID, "^", MID)


def dev(model, measure, stat):
    d = pd.read_csv(D / f"dev_results_{model}.csv")
    unit = "recording" if model in ("birdnet", "perch2n") else "window1"
    r = d[(d.unit == unit) & d.inputs.str.startswith("transplanted") & (d.arm == "full-bm10") & (d.measure == measure) & (d.statistic == stat)]
    assert len(r) == 1, (model, measure, stat, len(r))
    return r.iloc[0][["est", "lo", "hi"]].astype(float).values


def context():
    ms = [("FreqRISE OLS (band H)",) + MASK + ("Masking $F$",), ("direct: tp - tp without band H",) + REM + ("Direct removal $A$",),
          ("transplant effect: tp - clean",) + INTRO + ("Introduction $I$",)]
    fig = plt.figure(figsize=(W2, 72 * MM)); a = fig.add_axes([.145, .165, .40, .70]); b = fig.add_axes([.585, .165, .40, .70], sharey=a)
    for ax, st in ((a, "mean over kept species"), (b, "tracking (species mean)")):
        for i, (m, _) in enumerate(MODELS):
            for k, (me, c, mk, mf, _) in enumerate(ms):
                e, lo, hi = dev(m, me, st); point(ax, e, 3 - i + .24 - .24 * k, lo, hi, c, mk, mfc=mf)
        for y in (.5, 1.5, 2.5): ax.axhline(y, color=GRID, lw=.6)
        ax.axvline(0, color=INK, lw=.7); ax.set_ylim(-.5, 3.5); ax.tick_params(axis="y", length=0)
    a.set(yticks=[3, 2, 1, 0], xlim=(-1.1, .1), xlabel="Mean over 14 outputs (logits)"); a.set_yticklabels([n for _, n in MODELS])
    b.set(xlim=(-.06, .32), xlabel="Species tracking (logits)"); plt.setp(b.get_yticklabels(), visible=False)
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, mfc=mf, ms=4.8, lw=1, label=l) for _, c, mk, mf, l in ms], loc="upper center",
               bbox_to_anchor=(.565, 1.0), ncol=3, columnspacing=2.2)
    letter(a, "a"); letter(b, "b")
    save(fig, OUT, "Fig2")


def units(m):
    d = pd.read_csv(D / f"units_{m}_{'recording' if m in ('birdnet', 'perch2n') else 'window1'}.csv")
    return d


def agreement():
    r = pd.read_csv(D / "s2_F_A_by_model_rule.csv"); r = r[(r.set == "heldout") & (r.rule_min_matched_units == 20)].set_index(["model", "arm"])
    ua = pd.read_csv(D / "s2_unit_agreement.csv"); ua = ua[(ua.set == "heldout") & (ua.subset == "all eligible") & (ua.arm == "full-bm10")].set_index("model")
    fig = plt.figure(figsize=(W2, 112 * MM))
    a = fig.add_axes([.145, .615, .84, .335])
    for i, (m, _) in enumerate(MODELS):
        for k, (arm, c, mk) in enumerate((("full", U, "o"), ("bm10", M, "s"), ("full-bm10", INK, "D"))):
            fc = "white" if mk == "D" else c
            v = r.loc[(m, arm)]; point(a, v.F_minus_A, 3 - i + .25 - .25 * k, v.F_minus_A_lo, v.F_minus_A_hi, c, mk, mfc=fc)
    for y in (.5, 1.5, 2.5): a.axhline(y, color=GRID, lw=.6)
    a.axvline(0, color=INK, lw=.7); a.set(ylim=(-.5, 3.5), yticks=[3, 2, 1, 0], xlim=(-.21, .21), xlabel="Tracking under masking minus tracking under removal (logits)")
    a.set_yticklabels([n for _, n in MODELS]); a.tick_params(axis="y", length=0)
    a.legend(handles=[Line2D([], [], color=c, marker=mk, mfc="white" if mk == "D" else c, ms=4.6, lw=1, label=l) for c, mk, l in ((U, "o", "Unfiltered arm"), (M, "s", "Band-matched arm"), (INK, "D", "Unfiltered minus band-matched"))],
             loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, borderaxespad=0, columnspacing=2)
    letter(a, "a", dy=4)
    # b: donor outputs
    axs = []
    for i, (m, n) in enumerate(MODELS):
        ax = fig.add_axes([.085 + i * .2305, .105, .2085, .322], sharex=axs[0] if axs else None, sharey=axs[0] if axs else None); axs.append(ax)
        d = units(m); d["ok"] = d["donor_species_scored"].astype(str).str.lower() == "true"
        d = d[d.ok]; assert len(d) == 369, (m, len(d))
        x, y = d["direct: tp - tp without band H | full-bm10"].values, d["FreqRISE OLS (band H) | full-bm10"].values
        rr = np.corrcoef(x, y)[0, 1]; assert abs(rr - ua.loc[m, "pearson_r"]) < 1e-4, (m, rr)
        z = np.abs(x) <= 1e-9
        L = 6.2; out = (np.abs(x) > L) | (np.abs(y) > L); print(m, "outside", out.sum(), "range", x.min().round(2), x.max().round(2), y.min().round(2), y.max().round(2), "A=0:", z.sum(), "r", rr.round(3))
        ax.plot([-L, L], [-L, L], color=MID, lw=.8, ls=DASH, zorder=1); ax.axhline(0, color=GRID, lw=.6, zorder=0); ax.axvline(0, color=GRID, lw=.6, zorder=0)
        ax.scatter(x[~z], y[~z], s=7, fc="none", ec=MID, lw=.55, zorder=2)
        if z.any(): ax.scatter(x[z], y[z], s=8, marker="x", c=INK, lw=.8, zorder=3)
        ax.set_aspect("equal"); ax.text(.5, 1.03, n, transform=ax.transAxes, ha="center", va="bottom"); ax.text(.04, .97, f"$r$ = {rr:.2f}", transform=ax.transAxes, va="top")
        if i: plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xticks=TICK, yticks=TICK, ylabel="Masking $F$ (logits)")
    fig.text(.535, .012, "Direct removal $A$ (logits)", ha="center", va="bottom")
    letter(axs[0], "b", dx=-.36, dy=4)
    save(fig, OUT, "Fig3")


LIM, TICK = 4.5, [-4, -2, 0, 2, 4]


def split():
    """Fig. 4: a, classifiers trained on all files, recipient bootstrap; b, fold classifiers for seen and withheld donors, joint bootstrap."""
    h = pd.read_csv(D / "split_half_vs_half.csv"); h = h[(h.set == "heldout") & (h.arm == "full-bm10") & (h.subset == "all eligible") & (h.split_seed == 20261222)].set_index("model")
    v = pd.read_csv(D / "split_half_vs_direct.csv"); v = v[(v.set == "heldout") & (v.arm == "full-bm10") & (v.subset == "all eligible") & v.estimate.str.contains("500")].drop_duplicates("model").set_index("model")
    q = pd.concat([pd.read_csv(D / f"withheld_{e}.csv") for e in ("birdnet", "perch2n")]); q = q[(q.arm == "full-bm10") & (q.rule == "K1")].set_index(["encoder", "classifiers", "stat"])
    fig = plt.figure(figsize=(W1, 98 * MM)); a = fig.add_axes([.315, .512, .660, .328]); b = fig.add_axes([.315, .111, .660, .326], sharex=a)
    def row(ax, y, r1, r2):
        for (e, lo, hi), dy, (c, mk, mf) in ((r1, .18, MASK), (r2, -.18, REM)): print(round(y, 1), mk, np.round([e, lo, hi], 2)); point(ax, e, y + dy, lo, hi, c, mk, ms=4.8, mfc=mf)
    for i, (m, n) in enumerate(MODELS): row(a, 3 - i, *(tuple(t.loc[m, ["pearson_r", "pearson_r_lo", "pearson_r_hi"]].astype(float)) for t in (h, v)))
    lab = []
    for i, (e, n, s) in enumerate((e, n, s) for e, n in MODELS[:2] for s in ("seen", "withheld")):
        row(b, 3 - i, *(tuple(q.loc[(e, f"fold|{s}", k), ["est", "group_lo", "group_hi"]].astype(float)) for k in ("halves", "r"))); lab.append(f"{n}, {s}")
    for ax, names, l, tx in ((a, [n for _, n in MODELS], "a", "All archive files, intervals over recipients"), (b, lab, "b", "Fold classifiers, intervals over recipients and groups")):
        for y in (.5, 1.5, 2.5): ax.axhline(y, color=GRID, lw=.6)
        ax.set(ylim=(-.5, 3.5), yticks=[3, 2, 1, 0]); ax.set_yticklabels(names); ax.tick_params(axis="y", length=0)
        ax.annotate(l, (0, 1), xycoords=("figure fraction", "axes fraction"), xytext=(4, 4), textcoords="offset points", fontsize=9, fontweight="bold", va="bottom"); ax.annotate(tx, (0, 1), xycoords=("figure fraction", "axes fraction"), xytext=(15, 4), textcoords="offset points", fontsize=8, va="bottom")
    plt.setp(a.get_xticklabels(), visible=False); a.set(xlim=(0, 1), xticks=[0, .2, .4, .6, .8, 1]); b.set_xlabel("Pearson correlation, 369 donor outputs")
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, mfc=mf, ms=4.8, lw=1, label=l) for (c, mk, mf), l in ((MASK, "Masking half 1 vs masking half 2"), (REM, "Masking (all 500 masks) vs direct removal"))], loc="upper left", bbox_to_anchor=(.03, 1.0), borderaxespad=.2)
    save(fig, OUT, "Fig4")


def steps():
    """Fig. 4: agreement with removal by number of lower band groups kept (five-band combinations)."""
    d0 = pd.read_csv(D / "shapley_contexts.csv")
    fig = plt.figure(figsize=(W1, 76 * MM)); X0, Y0, W_, H_ = (.150, .570), (.576, .146), .405, .343
    for i, (m, n) in enumerate(MODELS):
        d = d0[d0.model == m].set_index("estimate"); a = fig.add_axes([X0[i % 2], Y0[i // 2], W_, H_]); g = d.loc[["k0", "k1", "k2", "k3"]]
        a.axhline(d.r_A["masks500"], color=EXPL, lw=1.4, ls=DASH)
        a.errorbar(range(4), g.r_A, yerr=[g.r_A - g.r_A_lo, g.r_A_hi - g.r_A], ecolor=INK, **EB)
        a.plot(range(4), g.r_A, "-s", color=INK, mfc="white", ms=4.4, lw=1.1)
        a.set(xlim=(-.35, 3.35), ylim=(-.25, 1.25), xticks=range(4), yticks=[0, .5, 1])
        a.text(.04, .97, n, transform=a.transAxes, va="top", ha="left")
        if i % 2: a.set_yticklabels([])
        if i < 2: a.set_xticklabels([])
    fig.text(.56, .012, "Lower groups kept (of 4)", ha="center", va="bottom"); fig.text(.008, .50, "Pearson correlation with removal", rotation=90, ha="left", va="center")
    fig.legend(handles=[Line2D([], [], color=INK, marker="s", mfc="white", ms=4.4, lw=1.1, label="Mean effect of high band"), Line2D([], [], color=EXPL, lw=1.4, ls=DASH, label="Masking")],
               loc="upper left", bbox_to_anchor=(.03, 1.0), borderaxespad=.2, ncol=2, columnspacing=1.2)
    save(fig, OUT, "Fig5")


def cancel():
    """Fig. S1: discrepancy F - A of every donor output in the two training arms"""
    F_, A_ = "FreqRISE OLS (band H)", "direct: tp - tp without band H"; lo, hi = -8.4, 6.4; fig = plt.figure(figsize=(140 * MM, 141 * MM)); axs = []
    ua = pd.read_csv(D / "s2_unit_agreement.csv"); ua = ua[(ua.set == "heldout") & (ua.subset == "all eligible")].set_index(["model", "arm"]).median_abs_F_minus_A
    for i, (m, n) in enumerate(MODELS):
        ax = fig.add_axes([(16 + (i % 2) * 63) / 140, (76 - (i // 2) * 65) / 141, 58 / 140, 58 / 141], sharex=axs[0] if axs else None, sharey=axs[0] if axs else None); axs.append(ax)
        d = units(m); d = d[d.donor_species_scored.astype(str).str.lower() == "true"]; assert len(d) == 369
        eu, em = (d[f"{F_} | {k}"] - d[f"{A_} | {k}"] for k in ("full", "bm10")); assert eu.between(lo, hi).all() and em.between(lo, hi).all()
        for k, v in (("full", eu), ("bm10", em), ("full-bm10", eu - em)): assert abs(np.median(np.abs(v)) - ua[m, k]) < 1e-4
        ax.plot([lo, hi], [lo, hi], color=MID, lw=.8, ls=DASH, zorder=1); ax.axhline(0, color=GRID, lw=.6, zorder=0); ax.axvline(0, color=GRID, lw=.6, zorder=0); ax.scatter(eu, em, s=9, fc="none", ec=INK, lw=.55, zorder=2)
        ax.text(.5, 1.02, n, transform=ax.transAxes, ha="center", va="bottom"); ax.text(.035, .97, "Median $|F-A|$", transform=ax.transAxes, va="top", fontsize=8)
        for y, k, c, mk, l in ((.875, "full", U, "o", "Unfiltered"), (.805, "bm10", M, "s", "Band-matched"), (.735, "full-bm10", INK, "D", "Difference")):
            ax.plot(.055, y, mk, color=c, mfc="white" if mk == "D" else c, ms=4.4, transform=ax.transAxes); ax.text(.09, y, f"{l} {ua[m, k]:.2f}", transform=ax.transAxes, va="center", fontsize=8)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=range(-8, 7, 2), yticks=range(-8, 7, 2))
        if i % 2: plt.setp(ax.get_yticklabels(), visible=False)
        if i < 2: plt.setp(ax.get_xticklabels(), visible=False)
    fig.text((16 + 60.5) / 140, .008, "Discrepancy $F-A$ after unfiltered training (logits)", ha="center", va="bottom"); fig.text(.008, (11 + 61.5) / 141, "Discrepancy $F-A$ after band-matched training (logits)", ha="left", va="center", rotation=90)
    save(fig, OUT, "FigS1")


ALL = dict(concept=concept, context=context, agreement=agreement, split=split, steps=steps, cancel=cancel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help="figures to draw (default: all)")
    ap.add_argument("--data", type=Path, default=D, help="folder with the result tables (default: the tables stored next to this file)")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: $AUDIT_PAPER_OUT/figures or ./figures)")
    args = ap.parse_args()
    D, OUT = args.data, args.out
    for n in args.names or ALL:
        if n == "concept" and not args.names and not (D / "example_ex00.npz").exists():
            print(f"concept (Fig. 1) skipped: {D / 'example_ex00.npz'} missing (see paper/analysis/example_spectra.py)")
            continue
        ALL[n]()
