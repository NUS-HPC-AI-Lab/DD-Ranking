"""Recompute LRS mean and std from saved per-seed HLR and IOR. No training needed.

Usage: python tools/recompute_lrs.py "results/**/*.csv"

The old `lrs` column is ignored, because it was saved without the division by 100.
"""
import glob
import sys

import numpy as np
import pandas as pd


def lrs(hlr, ior, lam=0.5):
    alpha = (lam * ior - (1 - lam) * hlr) / 100
    return 100 * (np.exp(alpha) - np.exp(-1)) / (np.exp(1) - np.exp(-1))


print(f"{'file':60s} {'n':>2s} {'HLR':>13s} {'IOR':>13s} {'LRS':>13s}")
for pattern in sys.argv[1:]:
    for path in sorted(glob.glob(pattern, recursive=True)):
        df = pd.read_csv(path)
        if not {"hard_label_recovery", "improvement_over_random"} <= set(df.columns):
            continue
        h, i = df["hard_label_recovery"].to_numpy(float), df["improvement_over_random"].to_numpy(float)
        s = lrs(h, i)
        cells = " ".join(f"{x.mean():6.2f} ({x.std():4.2f})" for x in (h, i, s))
        print(f"{path[-60:]:60s} {len(h):2d} {cells}")
