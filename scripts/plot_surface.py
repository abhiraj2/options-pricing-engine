#!/usr/bin/env python3
"""
Usage: python3 scripts/plot_surface.py <surface_csv> <output_png>
       python3 scripts/plot_surface.py build/surface_output.csv docs/surface.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)

csv_path, out_path = sys.argv[1], sys.argv[2]
df = pd.read_csv(csv_path)

cols   = ["sigma", "price", "delta"]
titles = ["Implied vol surface", "Call price surface", "Delta surface"]

K_vals = sorted(df["K"].unique())
T_vals = sorted(df["T"].unique())

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col, title in zip(axes, cols, titles):
    Z  = df.pivot(index="T", columns="K", values=col).values
    im = ax.imshow(Z, origin="lower", aspect="auto",
                   extent=[min(K_vals), max(K_vals), min(T_vals), max(T_vals)])
    plt.colorbar(im, ax=ax)
    ax.set(xlabel="Strike K", ylabel="Expiry T (years)", title=title)

plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"Saved → {out_path}")
