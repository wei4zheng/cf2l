"""Figures 2 to 4 of the paper, drawn from the stored results.

Usage: python paper/figures.py
Duration groups are placed at the geometric middle of their range on a logarithmic axis.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

if '--help' in sys.argv or '-h' in sys.argv:
    print(__doc__)
    raise SystemExit
config = tempfile.TemporaryDirectory()
os.environ["MPLCONFIGDIR"] = config.name
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import FixedLocator, NullLocator

ANA, OUT = Path(__file__).resolve().parents[1] / "analysis", Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
FONT = "Palatino Linotype"
findfont(FontProperties(family=FONT), fallback_to_default=False)
mpl.rcParams.update({
    "font.family": FONT, "font.size": 9, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "axes.unicode_minus": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.45, "lines.linewidth": 1.4, "lines.markersize": 4.2,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 3, "ytick.major.pad": 3, "pdf.fonttype": 42})
ORANGE, BLUE, INK, GRAY = "#D4601C", "#2E6FB7", "#333333", "#777777"
XLABEL = "Video duration (s, logarithmic scale)"

load = lambda *p: json.loads(ANA.joinpath(*p).read_text("utf-8"))
bins = np.array(load("gain", "results2", "results.json")["bins"])
x = np.sqrt(bins[:, 0] * bins[:, 1])


def frame(width, height, columns):
    fig, axes = plt.subplots(1, columns, figsize=(width / 2.54, height / 2.54), squeeze=False)
    for ax in axes[0]:
        ax.set_xscale("log")
        ax.set_xlim(9.4, 430)
        ax.xaxis.set_major_locator(FixedLocator([15, 30, 60, 120, 240]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["15", "30", "60", "120", "240"])
        ax.set_xlabel(XLABEL)
        ax.grid(axis="y")
    return fig, axes[0]


def curve(ax, y, se, color, marker="o", style="-"):
    y, se = np.asarray(y, float), np.asarray(se, float)
    ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=color, alpha=0.16, linewidth=0)
    ax.plot(x, y, style, color=color, marker=marker, markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=3)
    return y


def save(fig, name):
    fig.canvas.draw()
    box = fig.bbox
    texts = [t for ax in fig.axes for t in ax.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    frames = [t.get_window_extent() for t in texts]
    for t, b in zip(texts, frames):
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= box.x1 + 0.5 and b.y1 <= box.y1 + 0.5, (name, "text outside the figure", t.get_text())
    for i, b in enumerate(frames):
        for j in range(i):
            assert not (b.overlaps(frames[j])), (name, "texts overlap", texts[i].get_text(), texts[j].get_text())
    for kind, dpi in (("png", 720), ("pdf", 600)):
        fig.savefig(OUT / f"{name}.{kind}", dpi=dpi, metadata={"CreationDate": None} if kind == "pdf" else None)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: two audiences, and what the algorithm adds
fig, (a, b) = frame(13.86, 6.4, 2)
random, algorithm = (load("measures", "results", f"curve_{k}cap_O1.json") for k in "RS")
curve(a, 100 * np.array(algorithm["mean"]), 100 * np.array(algorithm["se"]), ORANGE)
curve(a, 100 * np.array(random["mean"]), 100 * np.array(random["se"]), BLUE, "s")
a.set_ylim(0, 62)
a.set_yticks(range(0, 61, 10))
a.set_ylabel("Stay rate (%)")
a.text(12, 55.2, "Viewers chosen by the algorithm", color=ORANGE)
a.text(12, 25.0, "Viewers drawn at random", color=BLUE)
gain = load("gain", "results2", "results.json")["all"]["results"]["O1"]
beta, se = np.array(gain["beta"], float).ravel(), np.array(gain["se"], float).ravel()
if len(beta) == 9:
    beta, se = np.r_[0, beta], np.r_[0, se]
b.axhline(0, color="black", linewidth=0.6)
curve(b, beta, se, INK)
b.set_ylim(-2, 12.6)
b.set_yticks(range(-2, 13, 2))
b.set_yticklabels([str(v).replace("-", "\u2212") for v in range(-2, 13, 2)])
b.set_ylabel("Recommendation gain relative to\nthe shortest videos (pp)", linespacing=1.15)
fig.subplots_adjust(left=0.083, right=0.985, bottom=0.17, top=0.915, wspace=0.34)
for ax, s in ((a, "(a)"), (b, "(b)")):
    ax.text(0, 1.035, s, transform=ax.transAxes, ha="left", va="bottom")
save(fig, "Figure2")

# ---------------------------------------------------------------- Figure 3: taste fit under random exposure
fig, (a,) = frame(9.6, 6.2, 1)
fit = load("gain", "results", "results.json")["L1"]
curve(a, fit["beta"], fit["se"], BLUE, "s")
a.set_ylim(4, 12.4)
a.set_yticks(range(4, 13, 2))
a.set_ylabel("Best minus poorest taste fit,\nstay rate (pp)", linespacing=1.15)
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.175, top=0.965)
save(fig, "Figure3")

# ---------------------------------------------------------------- Figure 4: all creators together and videos of the same creator
fig, (a,) = frame(9.6, 6.2, 1)
free, within = (load("fixed_effects", "results", f"{k}_cap_O1.json") for k in ("K0", "K3"))
a.axhline(0, color="black", linewidth=0.6)
curve(a, 100 * np.array(free["beta"]), 100 * np.array(free["se"]), ORANGE)
curve(a, 100 * np.array(within["beta"]), 100 * np.array(within["se"]), GRAY, "^")
a.set_ylim(-6, 9)
a.set_yticks(range(-6, 9, 2))
a.set_yticklabels([str(v).replace("-", "\u2212") for v in range(-6, 9, 2)])
a.set_ylabel("Stay rate relative to\nthe shortest videos (pp)", linespacing=1.15)
a.text(12, 6.9, "All creators together", color=ORANGE)
a.text(12, -3.4, "Videos of the same creator", color="#555555")
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.175, top=0.965)
save(fig, "Figure4")

print("x", [round(float(v), 1) for v in x])
print("Figure 2a algorithm", [f"{100 * v:.1f}" for v in algorithm["mean"]], "random", [f"{100 * v:.1f}" for v in random["mean"]])
print("Figure 2b", [f"{v:.2f}" for v in beta], [f"{v:.2f}" for v in se])
print("Figure 3", [f"{v:.2f}" for v in fit["beta"]])
print("Figure 4", [f"{100 * v:.2f}" for v in free["beta"]], [f"{100 * v:.2f}" for v in within["beta"]])
