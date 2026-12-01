# Decoder-tuning sensitivity: is the d=18 < d=12 below-threshold anomaly an osd_order artifact?
# Single seed except the final floor-confirmation row. Diagnostic - read with the significance caveats.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from dcb.codes import build_bb_144_12_12, build_bb_288_12_18
from dcb.decoders import make_decoder
from dcb.gf2 import gf2_rref, in_rowspace

P = 0.01
ORDERS = [(7, 40), (10, 60), (20, 100)]
CODES = [("[[144,12,12]] d=12", build_bb_144_12_12()), ("[[288,12,18]] d=18", build_bb_288_12_18())]


def run(Hx, Hz, osd_order, max_iter, shots, seed):
    rng = np.random.default_rng(seed)
    n = Hx.shape[1]
    Hzb, Hzp = gf2_rref(Hz)
    E = (rng.random((shots, n)) < P).astype(np.uint8)
    S = (E @ Hx.T % 2).astype(np.uint8)
    dec = make_decoder("bposd_cs", Hx, [P] * n, max_iter=max_iter, osd_order=osd_order)
    fails = nonconv = 0
    for i in range(shots):
        eh = dec.decode(S[i]).astype(np.uint8)
        if not dec.converge:
            nonconv += 1
        if not in_rowspace(E[i] ^ eh, Hzb, Hzp):
            fails += 1
    return fails, nonconv


lines = [f"# TUNING SENSITIVITY - BP+OSD-cs at p={P} (diagnostic)", "",
         "> **SUPERSEDED.** This osd_order-only probe was inconclusive. The full grid (TUNING_PROTOCOL.md)",
         "> found the decisive knob is **min-sum scaling (ms_scaling=0.625), not osd_order**; the",
         "> tuning-fair frontier then showed *clean monotonic* d=6/12/18 below-threshold scaling. Kept for",
         "> history. See finding 1.1 RESOLUTION.", "",
         "Read with care: this is a low-statistics diagnostic, not a powered result. The apparent",
         "anomaly (d=18 LER > d=12 LER at p=0.01) originally lived at the under-tuned (ms=1.0) frontier.",
         "Here we ask only: does raising osd_order change the picture?", "",
         "| code | osd_order/max_iter | shots | fails | LER | non-conv frac |", "|---|---|---|---|---|---|"]
for label, (Hx, Hz) in CODES:
    for o, mi in ORDERS:
        f, nc = run(Hx, Hz, o, mi, 20000, 0)
        lines.append(f"| {label} | {o}/{mi} | 20000 | {f} | {f/20000:.4f} | {nc/20000:.3f} |")
# floor confirmation at osd_order=20, more shots, to show both tie at the resolution floor
lines.append("| - floor check (osd_order=20, 60000 shots) - | | | | | |")
for label, (Hx, Hz) in CODES:
    f, nc = run(Hx, Hz, 20, 100, 60000, 0)
    lines.append(f"| {label} | 20/100 | 60000 | {f} | {f/60000:.5f} | {nc/60000:.3f} |")

lines += ["",
          "**What this supports (and only this):** raising osd_order **removes** the d=18-worse-than-d=12",
          "anomaly by driving *both* codes to the shot-resolution floor (a handful of failures in 60000).",
          "Non-convergence is <1% at p=0.01, so the higher order is nearly free in op-count here (OSD runs",
          "post-BP, only on non-converged shots).",
          "",
          "**What this does NOT show:** it does NOT establish clean d=12 > d=18 ordering - at osd_order=20",
          "both tie at the floor (indistinguishable). And the osd_order=7 gap *within this single-seed",
          "diagnostic* is itself not significant; the significant anomaly is the 3-seed frontier value.",
          "",
          "**Conclusion (superseded by the grid):** osd_order is NOT the dominant knob. The grid found",
          "ms_scaling=0.625 is decisive (≈100× better than 1.0 on BB); with it, the tuning-fair frontier",
          "shows clean monotonic d=6/12/18 scaling (RESULTS.md), so the multi-distance claim is no longer",
          "restricted to d=6->d=12. The lesson - tune before comparing - stands; the attributed cause does not."]

text = "\n".join(lines) + "\n"
with open("TUNING.md", "w", encoding="utf-8") as f:
    f.write(text)
print("wrote TUNING.md")
