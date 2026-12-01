# Extension experiments (background). (1) deeper below-threshold point for circuit-level [[72,12,6]];
# (2) FIRST circuit-level data for [[144,12,12]] (d=12) - the 2nd circuit-level distance (spec item 5).
# Cheap universal decoders only (osd_cs is impractical at this size). Saves incrementally.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_144_12_12, build_bb_72_12_6
from dcb.provenance import make_record
from dcb.sweep import sweep_circuit_universal

KINDS = ("bposd0", "bplsd")
records = []
os.makedirs("results", exist_ok=True)
out = os.path.join("results", "circuit_bb_ext.json")


def save():
    with open(out, "w") as f:
        json.dump(records, f, indent=1)


def run(label, dist, Hx, Hz, rounds, p, shots, seeds):
    circ = build_bb_memory_circuit(Hx, Hz, rounds=rounds, p=p)
    for seed in seeds:
        r = sweep_circuit_universal(circ, shots=shots, seed=seed, kinds=KINDS)
        for k, v in r.items():
            records.append(make_record(label, dist, k, p, seed, v))
        save()
        snap = " ".join(f"{k}={r[k]['ler']:.4f}/{r[k]['us_per_shot']:.0f}us" for k in KINDS)
        print(f"[{label} d={dist} p={p} seed={seed}] {snap}", flush=True)


# (1) deeper below-threshold point for the existing d=6 code (fast first).
Hx6, Hz6 = build_bb_72_12_6()
run("bb72_circuit", 6, Hx6, Hz6, rounds=6, p=0.0005, shots=4000, seeds=[0, 1])

# (2) 2nd circuit-level distance: [[144,12,12]], rounds=d=12 (heavy; capped shots, 1 seed).
Hx12, Hz12 = build_bb_144_12_12()
for p in (0.002, 0.003):
    run("bb144_circuit", 12, Hx12, Hz12, rounds=12, p=p, shots=120, seeds=[0])

save()
print(f"\nDONE. {len(records)} records -> {out}", flush=True)
