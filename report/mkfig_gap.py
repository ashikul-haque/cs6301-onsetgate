"""The identity gap in one picture: what codebook recovery checks and what it does not.

Two candidates on the same hop-position grid. Both satisfy the published admission rule, which
asks only whether each hop position's cell is busy. Only one has a burst that BEGAN at each hop
position; the other is stitched from unrelated devices' bursts running through those cells.
A schematic with no measured quantities.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
RED, TEAL, DARK = "#c1121f", "#2a9d8f", "#444444"

fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.42), gridspec_kw=dict(wspace=0.22))
HOPS = [(0, 3), (1, 0), (2, 4), (3, 1), (4, 5), (5, 2)]      # (hop index, subcarrier row)
NROW, NCOL = 6, 6

def grid(a, title):
    for r in range(NROW):
        for c in range(NCOL):
            a.add_patch(Rectangle((c, r), 1, 1, fc="white", ec="#cfcfcf", lw=0.5))
    for c, r in HOPS:
        a.add_patch(Rectangle((c, r), 1, 1, fc="none", ec=DARK, lw=1.1, ls=(0, (2, 1.2))))
    a.set_xlim(0, NCOL); a.set_ylim(0, NROW); a.set_aspect("equal"); a.axis("off")
    a.set_title(title, fontsize=7.4, pad=2, linespacing=1.12)
    a.text(NCOL / 2, -0.5, "hop position (time)", ha="center", va="top", fontsize=7.4, color=DARK)
    a.text(-0.3, NROW / 2, "subcarrier", ha="right", va="center", rotation=90, fontsize=7.4,
           color=DARK)

grid(ax[0], "(a) a transmitted frame\na burst begins in each cell")
for c, r in HOPS:
    ax[0].add_patch(Rectangle((c + 0.08, r + 0.2), 0.84, 0.6, fc=TEAL, ec="none"))
    ax[0].plot([c + 0.08], [r + 0.5], marker=">", ms=4.2, color=DARK, zorder=5)

grid(ax[1], "(b) a stitched candidate\nbusy cells, no burst begins")
others = [(3, -1.3, 2.2), (0, 0.4, 1.6), (4, 1.1, 2.5), (1, 1.9, 2.0), (5, 2.6, 2.4), (2, 4.2, 1.9)]
for r, x0, w in others:
    x1 = min(x0 + w, NCOL); x0c = max(x0, 0)
    ax[1].add_patch(Rectangle((x0c + 0.02, r + 0.2), x1 - x0c - 0.04, 0.6, fc=RED, alpha=0.55, ec="none"))
    if x0 > 0:
        ax[1].plot([x0 + 0.02], [r + 0.5], marker=">", ms=4.2, color=DARK, zorder=5)

plt.savefig(f"{OUT}/fig_gap.pdf", bbox_inches="tight", pad_inches=0.02)
print(f"wrote {OUT}/fig_gap.pdf")
