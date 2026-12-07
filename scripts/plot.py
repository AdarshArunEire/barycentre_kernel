"""Horizontal bar chart of the main result (ns/matrix, n = 4096) from results/bench.md.

Usage: .venv/bin/python scripts/plot.py   (needs matplotlib)
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

text = open("results/bench.md").read()
section = text.split("## Speed, n = 4096")[1].split("##")[0]
ns = {}
for line in section.splitlines():
    m = re.match(r"\| (\w+) .+? \| ([\d.]+) \|", line)
    if m:
        ns[m.group(1)] = float(m.group(2))

labels = ["sme", "a_acc", "neon", "naive"]
values = [ns["6"], ns["0b"], ns["5"], ns["1"]]

plt.barh(labels, values, color=plt.cm.viridis([0.0, 0.33, 0.66, 0.95]))
plt.gca().invert_yaxis()
plt.xlabel("ns per matrix (lower is better)")
plt.title("R·S·R, 20×20 fp64, n = 4096, one Apple M6 core")
plt.savefig("results/main.png")
