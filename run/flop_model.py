# FLOP analytic model + iso-LER Pareto figure (analysis only; reads results/frontier.json).
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dcb.analysis import aggregate, load
from dcb.flop import FLOPS_PER_EDGE, bp_flops_per_shot, fit_power_law, predict

agg = aggregate(load("results/frontier.json"))

# op-count vs distance for the BP stage (identical across BP/OSD-0/OSD-cs; use bposd_cs rows).
SURF = [(d, agg[("surface", d, "bposd_cs", 0.006)]["ops_per_shot_mean"]) for d in (3, 5, 7)]
BB = [(d, agg[(fam, d, "bposd_cs", 0.03)]["ops_per_shot_mean"])
      for fam, d in (("bb72", 6), ("bb144", 12), ("bb288", 18))]

L, W = [], lambda s: L.append(s)
W("# FLOP MODEL - analytic cost extrapolation")
W("")
W(f"FLOPs/shot (BP stage) = op-count × FLOPS_PER_EDGE, with FLOPS_PER_EDGE = {FLOPS_PER_EDGE:.0f} "
  "(a stated min-sum constant: check-node min/sign + bit-node sum per edge per iteration). The FLOP count "
  "is the op-count rescaled, so it inherits the op-count's machine-independence and BP-stage scope. The "
  "analytic value is the **power-law fit** op-count ≈ a|d, which extrapolates cost to distances too large "
  "to run. **Caveat: each fit uses only 3 distance points** - the exponents are indicative, not precise.")
W("")
for name, pts, extra in [("Surface (circuit-level)", SURF, [9, 11]),
                         ("BB QLDPC (code-capacity, p=0.03)", BB, [24])]:
    ds = [d for d, _ in pts]
    ops = [o for _, o in pts]
    alpha, a = fit_power_law(ds, ops)
    W(f"## {name}")
    W("")
    W("| d | op-count/shot | FLOPs/shot |")
    W("|---|---|---|")
    for d, o in pts:
        W(f"| {d} | {o:.0f} | {bp_flops_per_shot(o):.3e} |")
    W("")
    W(f"Fitted scaling: **op-count ≈ {a:.2g}|d^{alpha:.2f}**. Extrapolation:")
    for d in extra:
        po = predict(d, alpha, a)
        W(f"- d={d}: predicted op-count ≈ {po:.0f}, FLOPs/shot ≈ {bp_flops_per_shot(po):.2e} *(extrapolated)*.")
    W("")

with open("FLOP_MODEL.md", "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("wrote FLOP_MODEL.md")

# --- iso-LER Pareto figure: (wall-clock cost, LER) across decoders, BB family at p=0.03 ---
PRETTY = {"bp": "plain BP", "bposd0": "BP+OSD-0", "bposd_cs": "BP+OSD-cs", "bplsd": "BP-LSD"}
plt.figure(figsize=(6, 4))
for fam, d, mk in [("bb72", 6, "o"), ("bb144", 12, "s"), ("bb288", 18, "^")]:
    xs, ys, labs = [], [], []
    for k in ("bp", "bposd0", "bposd_cs", "bplsd"):
        x = agg[(fam, d, k, 0.03)]["us_per_shot_mean"]
        y = agg[(fam, d, k, 0.03)]["ler_mean"]
        xs.append(x); ys.append(max(y, 1e-4)); labs.append(k)
    plt.scatter(xs, ys, marker=mk, label=f"[[{ {6:72,12:144,18:288}[d] },12,{d}]]")
plt.xlabel("wall-clock µs/shot (this machine - cost axis)")
plt.ylabel("logical error rate (p=0.03)")
plt.xscale("log"); plt.yscale("log")
plt.title("BB code-capacity: cost/accuracy frontier (lower-left = better)")
plt.legend(fontsize=8); plt.grid(True, alpha=.3)
plt.tight_layout(); plt.savefig("results/fig3_pareto.png", dpi=130); plt.close()
print("wrote results/fig3_pareto.png")
