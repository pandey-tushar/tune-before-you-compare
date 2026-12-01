# Multi-seed min-sum sweep: the headline ms-scaling cliff was single-seed (99). Repeat
# the bb144 code-capacity sweep on three held-out seeds (99, 100, 101, all disjoint from reported 0,1,2)
# so the cliff at the library default carries error bars.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.codes import build_bb_144_12_12
from dcb.provenance import make_record
from dcb.sweep import sweep_code_capacity

Hx, Hz = build_bb_144_12_12()
MS = [0.3, 0.4, 0.5, 0.625, 0.7, 0.8, 0.9, 1.0]
SEEDS = (99, 100, 101)
records = []
os.makedirs("results", exist_ok=True)
OUT = "results/mssweep_multiseed.json"

for ms in MS:
    for seed in SEEDS:
        r = sweep_code_capacity(Hx, Hz, p=0.03, shots=4000, seed=seed,
                                osd_order=7, max_iter=60, ms_scaling_factor=ms)
        records.append(make_record("bb144_mssweep_ms", 12, "bposd_cs", 0.03, seed,
                                   {**r["bposd_cs"], "ms_scaling": ms}))
    with open(OUT, "w") as f:
        json.dump(records, f, indent=1)
    lers = [x["metrics"]["ler"] for x in records if x["metrics"]["ms_scaling"] == ms]
    print(f"  ms={ms}: LER {[round(l,4) for l in lers]} (seeds {SEEDS})", flush=True)

print(f"DONE. {len(records)} records -> {OUT}", flush=True)
