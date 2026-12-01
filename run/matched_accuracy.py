# Matched-accuracy cost comparison (review M2): for a target LER, the physical error rate p* each
# decoder needs to reach it, and the op-count there. Compares decoders at EQUAL accuracy.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from dcb.analysis import aggregate, load, matched_accuracy_p
from dcb.decoders import UNIVERSAL_KINDS

PRETTY = {"bp": "plain BP", "bposd0": "BP+OSD-0", "bposd_cs": "BP+OSD-cs", "bplsd": "BP-LSD"}
CODES = [("bb72", 6, "[[72,12,6]]"), ("bb144", 12, "[[144,12,12]]"), ("bb288", 18, "[[288,12,18]]")]
TARGETS = [0.10, 0.05]

agg = aggregate(load("results/frontier.json"))


def ops_at_p(fam, dist, kind, pstar):
    """Linear interpolation of op-count/shot at p=pstar over the swept points."""
    pts = sorted((p, a["ops_per_shot_mean"]) for (f, d, k, p), a in agg.items()
                 if f == fam and d == dist and k == kind and "ops_per_shot_mean" in a)
    ps = [p for p, _ in pts]
    return float(np.interp(pstar, ps, [o for _, o in pts])) if ps else float("nan")


lines = []
W = lines.append
W("# MATCHED-ACCURACY - cost to reach an equal logical error rate")
W("")
W("For each target LER we interpolate the p-sweep to find the physical error rate p* at which a decoder "
  "reaches it, and the BP op-count there. Comparing decoders at the SAME accuracy separates 'cost of "
  "decoding' from the accuracy deficit (review M2/C1). A decoder that tolerates a *higher* p* at the "
  "target LER is more error-tolerant (needs less hardware quality); its op-count is the decode price.")
W("")
for target in TARGETS:
    W(f"## Target LER = {target}")
    W("")
    W("| code | decoder | required p* | op-count/shot @ p* |")
    W("|---|---|---|---|")
    for fam, dist, label in CODES:
        for k in UNIVERSAL_KINDS:
            pstar = matched_accuracy_p(agg, fam, dist, k, target)
            if pstar is None:
                W(f"| {label} | {PRETTY[k]} | not bracketed | - |")
            else:
                W(f"| {label} | {PRETTY[k]} | {pstar:.4f} | {ops_at_p(fam, dist, k, pstar):.0f} |")
    W("")
    # interpretation: best vs worst tolerated p* on [[72,12,6]]
    ps = {k: matched_accuracy_p(agg, "bb72", 6, k, target) for k in UNIVERSAL_KINDS}
    ps = {k: v for k, v in ps.items() if v is not None}
    if "bposd_cs" in ps and "bp" in ps:
        W(f"On [[72,12,6]] at LER={target}: BP+OSD-cs tolerates p*={ps['bposd_cs']:.4f} vs plain BP "
          f"p*={ps['bp']:.4f} - OSD buys **{ps['bposd_cs']/ps['bp']:.2f}× more physical-error headroom** "
          f"at matched accuracy, at its higher per-shot op/wall-clock cost.")
    W("")

text = "\n".join(lines) + "\n"
with open("MATCHED_ACCURACY.md", "w", encoding="utf-8") as f:
    f.write(text)
print("wrote MATCHED_ACCURACY.md")
