"""Bar chart of the main result: ns/matrix per kernel, n = 4096, from results/bench.md.

Usage: .venv/bin/python scripts/plot.py   (needs matplotlib)
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

text = open("results/bench.md").read()
section = text.split("## Speed, n = 4096")[1].split("##")[0]

labels, ns = [], []
for line in section.splitlines():
    m = re.match(r"\| (\w+) (.+?) \| ([\d.]+) \|", line)
    if m:
        labels.append(m.group(1))
        ns.append(float(m.group(3)))

plt.bar(labels, ns)
plt.xlabel("step")
plt.ylabel("ns per matrix (lower is better)")
plt.title("R·S·R, 20×20 fp64, n = 4096, one Apple M6 core")
plt.savefig("results/main.png")
