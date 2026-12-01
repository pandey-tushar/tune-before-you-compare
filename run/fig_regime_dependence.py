# Figure: the optimal min-sum scaling is regime-dependent. Left: code-capacity [[144,12,12]] (3 held-out
# seeds) wants ms ~0.5 and the library default 1.0 is catastrophic. Right: circuit-level [[72,12,6]] wants
# ms = 1.0 (the default) and the code-capacity-optimal range is worst. The optimum flips between regimes.
# Reads results/mssweep_multiseed.json and results/circuit_mssweep.json.
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

cc = json.load(open("results/mssweep_multiseed.json"))
by_ms = defaultdict(list)
for r in cc:
    by_ms[r["metrics"]["ms_scaling"]].append(r["metrics"]["ler"])
cc_ms = sorted(by_ms)
cc_mean = [float(np.mean(by_ms[m])) for m in cc_ms]
cc_lo = [m_ - min(by_ms[k]) for m_, k in zip(cc_mean, cc_ms)]
cc_hi = [max(by_ms[k]) - m_ for m_, k in zip(cc_mean, cc_ms)]

ck = json.load(open("results/circuit_mssweep.json"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

ax1.errorbar(cc_ms, cc_mean, yerr=[cc_lo, cc_hi], fmt="o-", color="#1f77b4", capsize=3)
ax1.axvline(0.5, color="green", ls=":", alpha=.7)
ax1.axvline(1.0, color="red", ls="--", alpha=.7)
ax1.set_yscale("log")
ax1.set_xlabel("min-sum scaling factor")
ax1.set_ylabel("logical error rate")
ax1.set_title("Code-capacity [[144,12,12]], p=0.03\noptimum near 0.5; default 1.0 is catastrophic")
ax1.grid(True, alpha=.3)
ax1.text(0.47, cc_mean[2] * 0.28, "optimum\n~0.5", color="green", ha="center", fontsize=8)
ax1.text(0.97, cc_mean[-1] * 0.18, "library\ndefault\n(bad here)", color="red", ha="right", va="center",
         fontsize=8)

ck144 = json.load(open("results/circuit_mssweep_bb144.json"))
for p, mk, col in ((0.002, "s-", "#ff7f0e"), (0.003, "^-", "#d62728")):
    pts = sorted((r["metrics"]["ms_scaling"], r["metrics"]["ler"]) for r in ck if r["p"] == p)
    ax2.plot([m for m, _ in pts], [l for _, l in pts], mk, color=col, label=f"[[72,12,6]] d=6, p={p}")
for p, mk, col in ((0.002, "s--", "#9467bd"), (0.003, "^--", "#8c564b")):
    pts = sorted((r["metrics"]["ms_scaling"], r["metrics"]["ler"]) for r in ck144 if r["p"] == p)
    ax2.plot([m for m, _ in pts], [l for _, l in pts], mk, color=col, label=f"[[144,12,12]] d=12, p={p}")
ax2.axvline(0.5, color="green", ls=":", alpha=.7)
ax2.axvline(1.0, color="red", ls="--", alpha=.7)
ax2.set_xlabel("min-sum scaling factor")
ax2.set_ylabel("logical error rate")
ax2.set_title("Circuit level, two code families\noptimum at 1.0 for both; code-capacity value is worse")
ax2.legend(fontsize=7)
ax2.grid(True, alpha=.3)
ax2.text(1.0, min(l for _, l in sorted((r["metrics"]["ms_scaling"], r["metrics"]["ler"])
                                       for r in ck if r["p"] == 0.003)) * 0.85,
         "optimum\n=1.0", color="red", ha="center", va="top", fontsize=8)

fig.suptitle("Optimal decoder tuning is regime-dependent: the best min-sum scaling flips between noise models",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("results/fig6_regime_dependence.png", dpi=130)
plt.close(fig)
print("wrote results/fig6_regime_dependence.png")
