# Figure stub for the ms mechanism: left, how far check-to-var message magnitudes grow per BP iteration
# at each ms (the damping the scaling factor buys); right, the fraction of messages that saturate past the
# channel evidence. One line per (system, ms). Reads results/mechanism_ms.json.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

recs = [r for r in json.load(open("results/mechanism_ms.json"))
        if r["family"] != "minsum_validation"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
for r in recs:
    m = r["metrics"]
    curve = m["per_iter"]
    it = [c["iter"] for c in curve]
    label = f"{m['system']} ms={m['ms_scaling']}"
    style = "--" if m["ms_scaling"] >= 1.0 else "-"
    ax1.plot(it, [c["mean_abs_msg"] for c in curve], style, label=label)
    ax2.plot(it, [c["sat_frac"] for c in curve], style, label=label)

ax1.set_xlabel("BP iteration")
ax1.set_ylabel("mean |check-to-var message| (nats)")
ax1.set_title("Message magnitude growth")
ax1.grid(True, alpha=.3)
ax1.legend(fontsize=7)

ax2.set_xlabel("BP iteration")
ax2.set_ylabel("fraction of messages past the channel evidence")
ax2.set_title("Saturation")
ax2.grid(True, alpha=.3)
ax2.legend(fontsize=7)

fig.suptitle("Why min-sum scaling matters: undamped BP (ms=1.0) grows overconfident messages", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("results/fig7_mechanism_ms.png", dpi=130)
plt.close(fig)
print("wrote results/fig7_mechanism_ms.png")
