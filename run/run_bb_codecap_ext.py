# More BB code-capacity points: fill the curve into the above-threshold region to expose where the
# distance ordering crosses. Uses the SAME frozen tuning as the main frontier. Saves incrementally.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.provenance import make_record
from dcb.sweep import sweep_code_capacity

with open("tuning_config.json") as f:
    TUNE = json.load(f)

SEEDS = [0, 1, 2]
# new p-points: fill the gap and push above threshold. More shots where LER is lower.
PS = {0.015: 8000, 0.025: 6000, 0.04: 4000, 0.06: 4000, 0.07: 4000, 0.08: 4000}
CODES = [("bb72", build_bb_72_12_6, 6), ("bb144", build_bb_144_12_12, 12),
         ("bb288", build_bb_288_12_18, 18)]

records = []
os.makedirs("results", exist_ok=True)
out = os.path.join("results", "bb_codecap_ext.json")


def save():
    with open(out, "w") as f:
        json.dump(records, f, indent=1)


for label, builder, dist in CODES:
    Hx, Hz = builder()
    c = TUNE[label]
    for p, shots in PS.items():
        means = {}
        for seed in SEEDS:
            r = sweep_code_capacity(Hx, Hz, p=p, shots=shots, seed=seed,
                                    osd_order=c["osd_order"], max_iter=c["max_iter"],
                                    ms_scaling_factor=c["ms_scaling_factor"])
            for k, v in r.items():
                records.append(make_record(label, dist, k, p, seed, v))
                means.setdefault(k, []).append(v["ler"])
        save()
        cs = sum(means["bposd_cs"]) / len(means["bposd_cs"])
        print(f"[{label} d={dist} p={p}] BP+OSD-cs LER={cs:.4f} ({shots}sh x3)", flush=True)

save()
print(f"\nDONE. {len(records)} records -> {out}", flush=True)
