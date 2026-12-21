"""Draws the report figures (needs matplotlib).

results.pdf  from results.json, with 95% Wilson intervals (n = 500)
run.pdf      the two demo runs of aqua_seeker.py, replayed step by step
"""
import json
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

import aqua_seeker as aq

installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed)
plt.rcParams.update({"font.family": FONT,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#94A3B8", "text.color": "#1E293B",
                     "axes.labelcolor": "#1E293B", "xtick.color": "#475569",
                     "ytick.color": "#475569", "pdf.fonttype": 42})
# method: (label, colour, marker, line style); same everywhere
STYLE = {"aqua": ("AQUA-SEEKER", "#6D28D9", "o", "-"),
         "eig_only": ("EIG-only", "#0E9384", "s", "-"),
         "random": ("Random", "#64748B", "^", "--"),
         "fixed_grid": ("Fixed grid", "#64748B", "D", ":"),
         "no_test": ("No testing", "#A3AEBD", "v", "-.")}


def wilson(p, n, z=1.96):
    """95% interval for a proportion, as distances below and above p."""
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p - (mid - half), (mid + half) - p


def curve(ax, res, key, metric, methods, percent=True, ms=5, lw=1.6):
    """One line per method; intervals for the two main methods."""
    levels = list(res[key])
    xs = [float(v) for v in levels]
    for m in methods:
        label, colour, marker, ls = STYLE[m]
        ys = [res[key][v][m][metric] for v in levels]
        k = 100 if percent else 1
        if percent and m in ("aqua", "eig_only"):
            err = np.array([wilson(y, res["n"]) for y in ys]).T * k
            ax.errorbar(xs, [k * y for y in ys], yerr=err, color=colour, fmt="none",
                        elinewidth=lw * .7, capsize=ms * .5, alpha=.6)
        ax.plot(xs, [k * y for y in ys], color=colour, marker=marker, ls=ls,
                lw=lw, ms=ms, mec="white", mew=.6, label=label)
    ax.set_xticks(xs)
    ax.grid(axis="y", color="#E2E8F0", lw=.7)
    ax.set_axisbelow(True)


def results_figure(res, path):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
    curve(ax[0], res, "noise", "success", STYLE)
    curve(ax[1], res, "noise", "top1", ("aqua", "eig_only"))
    curve(ax[2], res, "mismatch", "success", ("aqua", "eig_only", "no_test"))
    for a, t, x in zip(ax, ("(a) Wet cell recommended (%)", "(b) True layout ranked first (%)",
                            "(c) Difficult case: wet cell (%)"),
                       ("Sensor noise", "Sensor noise", "Layout mismatch (noise 0.15)")):
        a.set_title(t, fontsize=8.5, loc="left", fontweight="bold")
        a.set_xlabel(x, fontsize=8)
        a.tick_params(labelsize=7.5)
        a.set_ylim(0, 100)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5,
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .08, 1, 1), w_pad=1.5)
    fig.savefig(path)
    plt.close(fig)


def replay(mismatch):
    """Runs the demo and recomputes the belief after each logged reading."""
    sc, log = aq.make_scenario(42, mismatch), []
    out = aq.run(sc, "aqua", 0.15, 123, log=log)
    start_step = min(map(min, sc.terrain))
    reach = [x for x in aq.CELLS if x not in sc.blocked and
             aq.astar(aq.START, x, sc.terrain, sc.blocked, start_step) < math.inf]

    def stats(b):
        return (aq.entropy(b) / math.log(2),
                max(sum(p for p, h in zip(b, sc.hypotheses) if x in h) for x in reach))
    belief, steps = sc.prior[:], []
    trace = [stats(belief)]
    for line in log:
        kind, r, c, seen = re.search(r"(survey|borehole)\s+at \((\d), (\d)\): (wet|dry)",
                                     line).groups()
        cell = (int(r), int(c))
        belief = aq.bayes_update(belief, sc.hypotheses, cell,
                                 aq.error_rate(kind, 0.15), seen == "wet")
        steps.append((cell, kind, seen))
        trace.append(stats(belief))
    return sc, out, steps, trace


def draw_map(ax, sc, steps, out, size=8):
    prior = np.array([[sum(p for p, h in zip(sc.prior, sc.hypotheses) if (r, c) in h)
                       for c in range(aq.GRID)] for r in range(aq.GRID)])
    mask = np.array([[(r, c) in sc.blocked for c in range(aq.GRID)] for r in range(aq.GRID)])
    ax.imshow(np.ma.array(prior, mask=mask), cmap=plt.get_cmap("Blues").with_extremes(bad="#1E293B"),
              vmin=0, vmax=prior.max() * 1.5)
    ax.set_xticks(range(aq.GRID))
    ax.set_yticks(range(aq.GRID))
    ax.tick_params(length=0, labelsize=size * .85)
    ax.set_xticks(np.arange(-.5, aq.GRID), minor=True)
    ax.set_yticks(np.arange(-.5, aq.GRID), minor=True)
    ax.grid(which="minor", color="white", lw=.8)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    groups = {}
    for i, (cell, _, seen) in enumerate(steps, 1):
        groups.setdefault(cell, ([], seen))[0].append(str(i))
    stops = [aq.START] + list(groups)
    for a, b in zip(stops, stops[1:]):
        ax.annotate("", (b[1], b[0]), (a[1], a[0]), arrowprops=dict(
            arrowstyle="-", color="#6D28D9", lw=size / 6, shrinkA=0, shrinkB=0))
    ax.plot(0, 0, "s", color="#6D28D9", ms=size * .7)
    for cell, (nums, seen) in groups.items():
        ax.text(cell[1], cell[0], ",".join(nums), ha="center", va="center", fontsize=size,
                fontweight="bold", color="white", zorder=5, bbox=dict(
                    boxstyle="round,pad=.28", fc="#1D4ED8" if seen == "wet" else "#9A3412", ec="white"))
    ax.add_patch(plt.Rectangle((out["cell"][1] - .5, out["cell"][0] - .5), 1, 1, fill=False,
                               ec="#BE185D", lw=size / 3.5, zorder=6))


def run_figure(path, figsize=(7.2, 2.5), size=8, dpi=None):
    normal, hard = replay(0.0), replay(0.20)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    draw_map(ax[0], normal[0], normal[2], normal[1], size)
    ax[0].set_title("(a) Normal case: tests", fontsize=size * 1.05, loc="left", fontweight="bold")
    for a, i, k, t in ((ax[1], 0, 1, "(b) Belief entropy (bits)"),
                       (ax[2], 1, 100, "(c) P(best cell is wet) (%)")):
        for (_, out, _, tr), colour, ls, mk, name in (
                (normal, "#6D28D9", "-", "o", "Normal"), (hard, "#BE185D", "--", "s", "Difficult")):
            a.plot(range(len(tr)), [k * s[i] for s in tr], color=colour, ls=ls, marker=mk,
                   ms=size * .6, lw=size / 5, mec="white", mew=.6,
                   label=f"{name}: {'wet' if out['success'] else 'dry'} well")
        a.set_title(t, fontsize=size * 1.05, loc="left", fontweight="bold")
        a.set_xlabel("Tests done", fontsize=size)
        a.set_xticks(range(6))
        a.tick_params(labelsize=size * .95)
        a.grid(axis="y", color="#E2E8F0", lw=.7)
        a.set_ylim(0, 5 if k == 1 else 105)
    ax[2].legend(fontsize=size * .95, frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    results = json.load(open("results.json"))
    results_figure(results, "results.pdf")
    run_figure("run.pdf")
