"""All report figures, grayscale and print-safe, built from final_stats.json."""
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from stats_lib import partial_resid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from resources import resource_of

OUT = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(OUT, "final_stats.json")))
MG = S["mgsm_per_lang"]
AF = S["afri_per_lang"]
MT = S["mt"]
PIVOTS = ["en", "es", "ru", "zh", "fr"]
N = 250

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 11,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3, "savefig.dpi": 400, "savefig.bbox": "tight",
})
GRID = "0.90"
FIT = "0.40"
BOX = {"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.6", "linewidth": 0.6}


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def fmt_p(p):
    if p < 0.001:
        return "p < 0.001"
    return "p = %.2f" % p if p >= 0.01 else "p = %.3f" % p


def reasoning_points():
    """MGSM languages (non-English) and AfriMGSM African languages except Swahili,
    which MGSM already covers."""
    pts = []
    for l, r in MG.items():
        if l != "en":
            pts.append((l, r["cla"]["en"], r["accuracy"], "mgsm"))
    for l, r in AF.items():
        if l not in ("en", "fr", "swa"):
            pts.append((l, r["cla"]["en"], r["accuracy"], "afri"))
    return pts


# =====================================================================================
# Process diagram with every variable and equation
# =====================================================================================
def pipeline():
    fig, ax = plt.subplots(figsize=(9.75, 7.75))
    ax.set_xlim(0, 9.75)
    ax.set_ylim(0, 7.75)
    ax.axis("off")
    H = 0.92

    def box(cx, top, w, title, lines, lw=1.0):
        ax.add_patch(FancyBboxPatch((cx - w / 2, top - H), w, H,
                     boxstyle="round,pad=0.02,rounding_size=0.06",
                     linewidth=lw, edgecolor="black", facecolor="white"))
        ax.text(cx, top - 0.20, title, ha="center", va="center", fontsize=10, fontweight="bold")
        for k, ln in enumerate(lines):
            ax.text(cx, top - 0.48 - 0.27 * k, ln, ha="center", va="center", fontsize=9.3)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                     linewidth=1.0, color="black", shrinkA=0, shrinkB=0))

    W = 4.55
    xl, xr = 2.4, 7.35
    left_top = [7.25, 6.11, 4.97, 3.83, 2.69]
    right_top = [7.25, 5.73, 4.21, 2.69]
    ax.text(xl, 7.55, "Alignment pathway (label-free, forward passes only)", ha="center",
            fontsize=10, style="italic", color="0.25")
    ax.text(xr, 7.55, "Task pathway (generation and scoring)", ha="center",
            fontsize=10, style="italic", color="0.25")
    left = [
        ("Parallel sentences", [r"FLORES-200 devtest, $n = 800$ per language",
                                r"language pair $(\ell, p)$, where $p$ is the pivot"]),
        ("Frozen LLM, one forward pass", [r"Qwen3-14B-Base, hidden states $h_t^{(L)} \in \mathbf{R}^{d}$",
                                          r"$d = 5120$, layers $L = 0, \ldots, 40$"]),
        ("Position-weighted mean pooling", [r"$e_s^{(L)} = \Sigma_t\, w_t\, h_t^{(L)}$,   $w_t = t\, /\, \Sigma_{t'}\, t'$",
                                            r"stacked over sentences: $E_\ell^{(L)} \in \mathbf{R}^{n \times d}$"]),
        ("Average neuron-wise correlation", [r"$\mathrm{ANC}^{(L)}(\ell,p) = d^{-1}\, \Sigma_j\, |\mathrm{corr}_s(E^{(L)}_{\ell,j},\, E^{(L)}_{p,j})|$",
                                             "mean absolute per-neuron correlation"]),
        ("Peak-layer alignment", [r"$\mathrm{CLA}(\ell,p) = \mathrm{max}_L\ \mathrm{ANC}^{(L)}(\ell,p) \in [0, 1]$",
                                  "read at the layer of maximal alignment"]),
    ]
    right = [
        ("Benchmarks", ["MT: FLORES-200, 28 source languages, 7 targets",
                        "reasoning: MGSM (11 languages), AfriMGSM (18)"]),
        ("$k$-shot prompting", ["MT: 5-shot, no instruction, left truncation",
                                r"reasoning: $k = 8$ native chain-of-thought exemplars"]),
        ("Greedy decoding and extraction", [r"stop at first blank line; $T_{\max} = 128$ or $512$",
                                            r"$\hat{a}_i$ read after the native answer phrase"]),
        ("Scoring per language", [r"MT: chrF++ (6, 2, $\beta = 2$), $z$-scored per target",
                                  r"$\mathrm{acc}(\ell) = M^{-1}\, \Sigma_i\, \mathbf{1}[\hat{a}_i = a_i^{*}]$,  $M = 250$"]),
    ]
    for (t, l), top in zip(left, left_top):
        box(xl, top, W, t, l)
    for (t, l), top in zip(right, right_top):
        box(xr, top, W, t, l)
    for i in range(len(left_top) - 1):
        arrow(xl, left_top[i] - H, xl, left_top[i + 1])
    for i in range(len(right_top) - 1):
        arrow(xr, right_top[i] - H, xr, right_top[i + 1])

    top, h = 1.42, 1.37
    ax.add_patch(FancyBboxPatch((0.08, top - h), 9.59, h,
                 boxstyle="round,pad=0.02,rounding_size=0.06",
                 linewidth=1.3, edgecolor="black", facecolor="white"))
    ax.text(4.875, top - 0.21, r"Cross-language analysis, for each pivot $p$", ha="center",
            va="center", fontsize=10, fontweight="bold")
    ax.text(4.875, top - 0.52,
            r"$x_\ell = \mathrm{CLA}(\ell,p)$, $y_\ell = \mathrm{perf}(\ell)$:  Pearson $r$, Spearman $\rho$, and "
            r"partial $\rho_{xy\cdot z} = \mathrm{corr}(\mathrm{res}(R_x|R_z),\, \mathrm{res}(R_y|R_z))$",
            ha="center", va="center", fontsize=9.3)
    ax.text(4.875, top - 0.81,
            r"$z$ = ordinal resource class;   pivots $p \in \{$en, es, ru, zh, fr, sw$\}$",
            ha="center", va="center", fontsize=9.3)
    ax.text(4.875, top - 1.09,
            r"95% confidence intervals and standard deviations from bootstrap resamples of languages",
            ha="center", va="center", fontsize=9.3)
    arrow(xl, left_top[-1] - H, xl, top)
    arrow(xr, right_top[-1] - H, xr, top)
    ax.text(xl + 0.1, (left_top[-1] - H + top) / 2, r"$x_\ell$", fontsize=11, va="center")
    ax.text(xr + 0.1, (right_top[-1] - H + top) / 2, r"$y_\ell$", fontsize=11, va="center")
    fig.savefig(os.path.join(OUT, "fig2_pipeline.png"))
    plt.close(fig)


# =====================================================================================
# Key finding: alignment tracks resource level, yet predicts quality beyond it
# =====================================================================================
def key_finding():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55),
                             gridspec_kw={"width_ratios": [1.0, 1.15, 1.15], "wspace": 0.32})
    ax = axes[0]
    tiers = {1: [], 2: [], 3: [], 4: []}
    for s, v in MT["source_level_z"]["per_source"].items():
        tiers[v["resource"]].append(v["cla_en"])
    for l, r in AF.items():
        if l in ("en", "fr", "swa"):
            continue
        tiers[resource_of(l)].append(r["cla"]["en"])
    data = [tiers[k] for k in (1, 2, 3, 4)]
    grid(ax, "y")
    ax.boxplot(data, positions=range(1, 5), widths=0.55, patch_artist=True,
               medianprops={"color": "black", "linewidth": 1.4},
               boxprops={"facecolor": "0.85", "edgecolor": "black", "linewidth": 0.8},
               whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8},
               showfliers=False, zorder=2)
    rng = np.random.default_rng(1)
    for i, vals in enumerate(data):
        jit = rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(np.full(len(vals), i + 1) + jit, vals, s=10, color="black", zorder=3, linewidths=0)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["%d\n(n=%d)" % (k, len(d)) for k, d in zip((1, 2, 3, 4), data)], fontsize=9.5)
    ax.set_xlabel("resource class")
    ax.set_ylabel("alignment to English (CLA)")
    ax.set_ylim(0, 0.9)
    ax.set_title("(a)", loc="left", fontsize=11)

    def partial_panel(ax, langs, xs, ys, zs, stat, tag, ylabel, open_set=()):
        ex, ey = partial_resid(np.array(xs), np.array(ys), np.array(zs))
        grid(ax)
        b, a = np.polyfit(ex, ey, 1)
        xl = np.linspace(ex.min(), ex.max(), 50)
        ax.plot(xl, b * xl + a, color=FIT, linewidth=1.1, zorder=2)
        for name, u, v in zip(langs, ex, ey):
            if name in open_set:
                ax.scatter(u, v, s=30, facecolor="white", edgecolor="black", linewidth=0.9, zorder=3)
            else:
                ax.scatter(u, v, s=26, color="black", zorder=3)
        ax.text(0.97, 0.04, "partial $\\rho$ = %.2f\n95%% CI [%.2f, %.2f]\n%s,  n = %d"
                % (stat["r"], stat["lo"], stat["hi"], fmt_p(stat["p"]), stat["n"]),
                transform=ax.transAxes, va="bottom", ha="right", fontsize=9.0, bbox=BOX)
        ax.axhline(0, color="0.6", linewidth=0.6, zorder=1)
        ax.axvline(0, color="0.6", linewidth=0.6, zorder=1)
        ax.set_xlabel("alignment | resource  (rank residual)")
        ax.set_ylabel(ylabel)
        ax.set_title(tag, loc="left", fontsize=11)

    ps = MT["source_level_z"]["per_source"]
    langs = list(ps)
    st = MT["source_level_z"]["partial_spearman_resource"]
    from scipy.stats import t as tdist
    n = len(langs)
    tt = st["r"] * np.sqrt((n - 3) / (1 - st["r"] ** 2))
    stat = {"r": st["r"], "lo": st["ci_low"], "hi": st["ci_high"], "n": n, "p": 2 * tdist.sf(abs(tt), n - 3)}
    partial_panel(axes[1], langs, [ps[l]["cla_en"] for l in langs], [ps[l]["score"] for l in langs],
                  [ps[l]["resource"] for l in langs], stat, "(b) translation",
                  "chrF++ | resource  (rank residual)")
    pts = reasoning_points()
    partial_panel(axes[2], [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts],
                  [resource_of(p[0]) for p in pts], S["pooled"]["partial"],
                  "(c) math reasoning (MGSM + AfriMGSM)", "accuracy | resource  (rank residual)",
                  open_set=[p[0] for p in pts if p[3] == "afri"])
    fig.savefig(os.path.join(OUT, "fig1_key_finding.png"))
    plt.close(fig)


# =====================================================================================
# Reasoning: alignment versus accuracy on both benchmarks, with binomial standard errors
# =====================================================================================
def reasoning_scatter():
    pts = reasoning_points()
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    grid(ax)
    for kind, face, label in (("mgsm", "black", "MGSM"), ("afri", "white", "AfriMGSM")):
        sel = [p for p in pts if p[3] == kind]
        xs = np.array([p[1] for p in sel])
        ys = np.array([p[2] * 100 for p in sel])
        se = np.sqrt(ys / 100 * (1 - ys / 100) / N) * 100
        ax.errorbar(xs, ys, yerr=se, fmt="none", ecolor="black", elinewidth=0.8, capsize=2, zorder=2)
        ax.scatter(xs, ys, s=30, facecolor=face, edgecolor="black", linewidth=0.9, zorder=3, label=label)
    en = MG["en"]["accuracy"] * 100
    ax.axhline(en, color="0.45", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.42, en + 1.5, "English (%.1f%%)" % en, fontsize=8.5, color="0.3")
    offsets = {"fr": (7, -3), "de": (-2, -15), "es": (-3, 8), "ru": (-15, 6), "zh": (-8, -14),
               "ja": (6, -8), "th": (-17, 3), "bn": (6, -3), "sw": (6, -3), "te": (6, -3)}
    for l, x, y, kind in pts:
        if kind == "mgsm":
            dx, dy = offsets.get(l, (4, 3))
            ax.annotate(l, (x, y * 100), xytext=(dx, dy), textcoords="offset points", fontsize=8.3,
                        color="0.25")
    # lowest band: alignment does not rank the languages inside it
    band = [p for p in pts if p[3] == "afri"]
    bx = [p[1] for p in band]
    ax.add_patch(Ellipse(((min(bx) + max(bx)) / 2, 12.5), max(bx) - min(bx) + 0.07, 23, fill=False,
                         edgecolor="black", linewidth=0.9, linestyle=(0, (3, 2)), zorder=4))
    rs = S["afri_no_swa"]["spearman"]
    ax.annotate("within this band, alignment does not\nrank languages ($\\rho$ = %.2f, n = %d)"
                % (rs["r"], rs["n"]), xy=(max(bx) + 0.03, 20), xytext=(0.30, 40), fontsize=8.5,
                arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 0.8}, bbox=BOX)
    ax.axvline(0.6, color="0.6", linewidth=0.8, linestyle=":", zorder=1)
    ax.text(0.595, 3, "CLA = 0.6", fontsize=8.3, color="0.35", ha="right")
    sp = S["pooled"]["spearman"]
    ax.text(0.02, 0.97, "$\\rho$ = %.2f  [%.2f, %.2f]\n%s,  n = %d"
            % (sp["r"], sp["lo"], sp["hi"], fmt_p(sp["p"]), sp["n"]),
            transform=ax.transAxes, va="top", fontsize=9.2, bbox=BOX)
    ax.set_xlim(0.07, 0.84)
    ax.set_ylim(0, 100)
    ax.set_xlabel("alignment to English (CLA)")
    ax.set_ylabel("accuracy (%)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=8.6, frameon=True, framealpha=1, edgecolor="0.6")
    fig.savefig(os.path.join(OUT, "fig3_reasoning.png"))
    plt.close(fig)


# =====================================================================================
# Hub structure: (a) alignment heat map with dendrogram, (b) pivot bootstrap box plots
# =====================================================================================
def hub():
    fig = plt.figure(figsize=(11.0, 4.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.55, 2.4, 0.85, 2.6], wspace=0.04)
    ax_d = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[0, 3])
    langs = list(MG)
    M = np.zeros((len(langs), len(PIVOTS)))
    mask = np.zeros_like(M, dtype=bool)
    for i, l in enumerate(langs):
        for j, p in enumerate(PIVOTS):
            M[i, j] = MG[l]["cla"][p]
            if l == p:
                mask[i, j] = True
    M_imp = M.copy()
    for i in range(len(langs)):
        others = [M[i, j] for j in range(len(PIVOTS)) if not mask[i, j]]
        for j in range(len(PIVOTS)):
            if mask[i, j]:
                M_imp[i, j] = float(np.mean(others))
    dn = dendrogram(linkage(M_imp, method="average"), orientation="left", ax=ax_d,
                    color_threshold=0, above_threshold_color="black", no_labels=True)
    ax_d.axis("off")
    order = dn["leaves"][::-1]
    Mo, mo = M[order], mask[order]
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("white")
    ax_h.imshow(np.ma.array(Mo, mask=mo), cmap=cmap, vmin=0.25, vmax=0.85, aspect="auto")
    for i in range(Mo.shape[0]):
        for j in range(Mo.shape[1]):
            if mo[i, j]:
                ax_h.text(j, i, "self", ha="center", va="center", fontsize=8, color="0.4", style="italic")
            else:
                v = Mo[i, j]
                ax_h.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=8.5,
                          color="white" if v > 0.62 else "black")
    ax_h.set_xticks(range(len(PIVOTS)))
    ax_h.set_xticklabels(PIVOTS)
    ax_h.set_yticks(range(len(order)))
    ax_h.set_yticklabels([langs[k] for k in order])
    ax_h.yaxis.tick_right()
    ax_h.tick_params(length=0)
    ax_h.set_xlabel("pivot language $p$")
    ax_h.set_title("(a) CLA($\\ell$, $p$)", loc="left", fontsize=11)
    ax_d.set_ylim(0, 10 * len(langs))

    grid(ax_b, "y")
    dists = [np.array(json.load(open(os.path.join(OUT, "boots_mgsm_%s.json" % p)))["boots"]) for p in PIVOTS]
    ax_b.boxplot(dists, positions=range(1, 6), widths=0.55, patch_artist=True, whis=(2.5, 97.5),
                 medianprops={"color": "black", "linewidth": 1.2},
                 boxprops={"facecolor": "0.85", "edgecolor": "black", "linewidth": 0.8},
                 whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8},
                 showfliers=False, zorder=2)
    pts = [S["mgsm_pivots"][p]["r"] for p in PIVOTS]
    ax_b.scatter(range(1, 6), pts, s=30, color="black", zorder=4, marker="D")
    ax_b.axhline(0, color="0.45", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax_b.set_xticks(range(1, 6))
    ax_b.set_xticklabels(PIVOTS)
    ax_b.set_ylim(0, 1.05)
    ax_b.set_xlabel("pivot language $p$")
    ax_b.set_ylabel("Pearson r (CLA vs MGSM accuracy)")
    ax_b.set_title("(b)", loc="left", fontsize=11)
    yb = 0.45
    ax_b.plot([0.72, 5.28], [yb, yb], color="black", linewidth=0.9)
    ax_b.plot([0.72, 0.72], [yb, yb + 0.04], color="black", linewidth=0.9)
    ax_b.plot([5.28, 5.28], [yb, yb + 0.04], color="black", linewidth=0.9)
    ax_b.text(3.0, 0.40, "all 95% intervals overlap", ha="center", va="top", fontsize=8.8)
    fig.savefig(os.path.join(OUT, "fig4_hub.png"))
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    key_finding()
    reasoning_scatter()
    hub()
    print("figures written")
