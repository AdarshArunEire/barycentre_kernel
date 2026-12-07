"""Horizontal bar chart of the main result (ns/matrix, n = 4096) from results/bench.md.

Same look as the RFD figures. Usage: .venv/bin/python scripts/plot.py (needs matplotlib)
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SME = "#20a386"
ACCELERATE = "#3e4c8a"
OTHER = "#a7afb2"
INK = "#232A2D"
GREY = "#7E898E"
GRID = "#E4E7E5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "savefig.facecolor": "white",
})

text = open("results/bench.md").read()
section = text.split("## Speed, n = 4096")[1].split("##")[0]
ns = {}
for line in section.splitlines():
    m = re.match(r"\| (\w+) .+? \| ([\d.]+) \|", line)
    if m:
        ns[m.group(1)] = float(m.group(2))

bars = [("sme", ns["6"], SME), ("a_acc", ns["0b"], ACCELERATE),
        ("neon", ns["5"], OTHER), ("naive", ns["1"], OTHER)]

fig, axis = plt.subplots(figsize=(10.5, 3.8))
fig.subplots_adjust(left=0.1, right=0.96, top=0.8, bottom=0.18)
fig.text(0.03, 0.96, "R·S·R per 20×20 matrix, one Apple M6 core",
         fontsize=15, fontweight="bold", va="top")

for y, (_, value, colour) in enumerate(bars):
    axis.barh(y, value, color=colour, height=0.6)
    axis.annotate(f"{value:,.0f} ns", (value, y), xytext=(7, 0),
                  textcoords="offset points", va="center", ha="left",
                  color=INK, fontsize=10.5)

axis.set_yticks(range(len(bars)), [name for name, _, _ in bars])
axis.set_ylim(len(bars) - 0.4, -0.6)
axis.set_xlim(0, 4700)
axis.set_xlabel("←  ns per matrix, lower is better  (fp64, n = 4096)", labelpad=8)
axis.set_axisbelow(True)
axis.grid(axis="x", color=GRID, linewidth=0.8)
axis.tick_params(axis="y", length=0, pad=9)

fig.legend(handles=[Patch(color=SME, label="SME"),
                    Patch(color=ACCELERATE, label="Apple Accelerate"),
                    Patch(color=OTHER, label="other")],
           loc="upper right", bbox_to_anchor=(0.97, 0.97), frameon=False, ncol=3)

fig.savefig("results/main.png", dpi=180, bbox_inches="tight")
