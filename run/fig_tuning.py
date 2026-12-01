# Min-sum scaling sensitivity figure for Section 4.1: BB code-capacity LER vs ms_scaling (held-out seed 99,
# p=0.03), showing the cliff at the library default 1.0.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("results/tuning_evidence.json"))
LABEL = {"bb72": "[[72,12,6]]", "bb144": "[[144,12,12]]", "bb288": "[[288,12,18]]"}

plt.figure(figsize=(6, 4))
for fam, mk in (("bb72", "o"), ("bb144", "s"), ("bb288", "^")):
    pts = sorted((x["metrics"]["ms_scaling"], x["metrics"]["ler"]) for x in r if x["family"] == f"{fam}_mssweep")
    xs = [ms for ms, _ in pts]
    ys = [max(ler, 5e-5) for _, ler in pts]   # floor for log scale
    plt.plot(xs, ys, mk + "-", label=LABEL[fam])
plt.axvline(1.0, color="red", ls="--", alpha=.6, label="ldpc default (1.0)")
plt.axvline(0.625, color="green", ls=":", alpha=.6, label="frozen (0.625)")
plt.xlabel("min-sum scaling factor")
plt.ylabel("logical error rate (code-capacity, p=0.03)")
plt.yscale("log")
plt.title("Tuning sensitivity: only the library default is catastrophic")
plt.legend(fontsize=8)
plt.grid(True, alpha=.3)
plt.tight_layout()
plt.savefig("results/fig4_ms_sensitivity.png", dpi=130)
plt.close()
print("wrote results/fig4_ms_sensitivity.png")
