# Figure for the circuit-level learned-decoder demonstration ([[72,12,6]], 6 rounds). The learned MLP is
# compared to BP-OSD at the in-regime-optimal tuning (ms=1.0, green: correctly tuned for circuit level) and
# at the code-capacity value transferred in (ms=0.625, gray: mis-tuned here). Reads results/ml_circuit_demo.json.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("results/ml_circuit_demo.json"))
rows = sorted((x["p"], x["metrics"]) for x in r)
ps = [p for p, _ in rows]
ml = [m["ml"] for _, m in rows]
inr = [m["bposd_inregime"] for _, m in rows]
trf = [m["bposd_transferred"] for _, m in rows]

x = np.arange(len(ps))
w = 0.27
plt.figure(figsize=(6.4, 4.2))
plt.bar(x - w, ml, w, label="learned MLP decoder", color="#d62728")
plt.bar(x, inr, w, label="BP-OSD, in-regime tuning (ms=1.0)", color="#2ca02c")
plt.bar(x + w, trf, w, label="BP-OSD, transferred tuning (ms=0.625)", color="#7f7f7f")
for xi, (m, g) in enumerate(zip(ml, inr)):
    plt.text(xi, g * 1.04, f"in-regime\nbest", ha="center", va="bottom", fontsize=7, color="#2ca02c")
plt.xticks(x, [f"p={p}" for p in ps])
plt.ylabel("logical error rate (circuit-level [[72,12,6]], 6 rounds)")
plt.title("Circuit level: BP-OSD with the wrong (transferred) tuning looks beatable,\n"
          "but the in-regime-tuned baseline is best")
plt.legend(fontsize=8, loc="upper left")
plt.grid(True, axis="y", alpha=.3)
plt.tight_layout()
plt.savefig("results/fig7_ml_circuit_demo.png", dpi=130)
plt.close()
print("wrote results/fig7_ml_circuit_demo.png")
