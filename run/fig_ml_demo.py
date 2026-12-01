# Figure for Key Result 1: a learned MLP decoder vs BP-OSD at the default and fair tunings, on
# code-capacity [[144,12,12]]. Shows the learned decoder is in the ballpark of the default baseline while
# the fairly-tuned baseline is one to two orders of magnitude better. Reads results/ml_demo.json.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("results/ml_demo.json"))
rows = sorted((x["p"], x["metrics"]) for x in r)
ps = [p for p, _ in rows]
ml = [m["ml"] for _, m in rows]
de = [m["bposd_default"] for _, m in rows]
fa = [m["bposd_fair"] for _, m in rows]

x = np.arange(len(ps))
w = 0.27
plt.figure(figsize=(6.2, 4))
plt.bar(x - w, ml, w, label="learned MLP decoder", color="#d62728")
plt.bar(x, de, w, label="BP-OSD, library default (ms=1.0)", color="#7f7f7f")
plt.bar(x + w, fa, w, label="BP-OSD, fair tuning (ms=0.625)", color="#2ca02c")
for xi, (m, d, f) in enumerate(zip(ml, de, fa)):
    plt.text(xi + w, f * 1.3, f"{m/f:.0f}x better\nthan learned", ha="center", va="bottom",
             fontsize=8, color="#2ca02c")
plt.yscale("log")
plt.xticks(x, [f"p={p}" for p in ps])
plt.ylabel("logical error rate (code-capacity [[144,12,12]])")
plt.title("A learned decoder matches the unfair baseline,\nbut a fairly-tuned BP-OSD is far better")
plt.legend(fontsize=8, loc="upper left")
plt.grid(True, axis="y", alpha=.3)
plt.tight_layout()
plt.savefig("results/fig5_ml_demo.png", dpi=130)
plt.close()
print("wrote results/fig5_ml_demo.png")
