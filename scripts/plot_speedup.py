#!/usr/bin/env python3
"""
Usage: python3 scripts/plot_speedup.py <results_json> <output_png>
       results_json: Google Benchmark --benchmark_format=json output
"""
import sys
import json
import matplotlib.pyplot as plt
import numpy as np

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)

with open(sys.argv[1]) as f:
    data = json.load(f)

benchmarks = {b["name"]: b["real_time"] for b in data["benchmarks"]
              if not b["name"].endswith(("_mean", "_median", "_stddev", "_cv"))}

labels, times = zip(*sorted(benchmarks.items(), key=lambda x: -x[1]))
times = np.array(times)
ref   = times[0]  # slowest = baseline

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["tab:blue"] + ["tab:orange"] * (len(labels) - 1)
bars = ax.barh(labels, ref / times, color=colors)
ax.bar_label(bars, fmt="%.1fx", padding=4)
ax.set(xlabel="Speedup (×)", title="Pricer speedup vs CPU serial")
ax.axvline(1.0, color="gray", linestyle="--", linewidth=0.8)
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=150)
print(f"Saved → {sys.argv[2]}")
