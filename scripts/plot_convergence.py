#!/usr/bin/env python3
"""
Usage: python3 scripts/plot_convergence.py <convergence_csv> <output_png>
CSV columns: N_paths,mc_price,bs_price,rel_error,std_error

Generate the convergence CSV with the --convergence flag once main.cpp
supports it, or produce it manually from increasing N_paths runs.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)

csv_path, out_path = sys.argv[1], sys.argv[2]
df = pd.read_csv(csv_path)

N   = df["N_paths"].values.astype(float)
err = df["rel_error"].values.astype(float)
se  = df["std_error"].values.astype(float)

# Log-log linear fit to measure convergence slope (should be ≈ -0.5)
log_N   = np.log10(N)
log_err = np.log10(err)
slope, intercept, r, *_ = stats.linregress(log_N, log_err)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: relative error
ax = axes[0]
ax.loglog(N, err, "o-", label="MC relative error")
ax.loglog(N, 10**intercept * N**slope, "--",
          label=f"Fit: slope={slope:.3f} (ideal −0.5)")
ax.set(xlabel="N paths", ylabel="Relative error vs BS",
       title="MC convergence (log-log)")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

# Right: std_error
ax = axes[1]
ax.loglog(N, se, "s-", color="tab:orange", label="MC std error")
ax.set(xlabel="N paths", ylabel="Std error ($)",
       title="MC standard error vs N paths")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"Convergence slope = {slope:.3f}  (ideal: −0.500)")
print(f"Saved → {out_path}")
