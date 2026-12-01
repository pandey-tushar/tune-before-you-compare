# Tighter circuit-level [[72,12,6]] curve: high shots at p=0.001/0.002/0.003 for resolved CIs.
# (Combines the "tighter d=6 curve" and "high-shot p=0.001 anchor" items.) OSD-0, the representative
# cheap universal decoder. Saves incrementally.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6
from dcb.provenance import make_record
from dcb.sweep import sweep_circuit_universal

SHOTS, SEEDS = 4000, [0, 1]
PS = [0.001, 0.002, 0.003]
Hx, Hz = build_bb_72_12_6()
records = []
os.makedirs("results", exist_ok=True)
out = os.path.join("results", "circuit_d6_tight.json")


def save():
    with open(out, "w") as f:
        json.dump(records, f, indent=1)


for p in PS:
    circ = build_bb_memory_circuit(Hx, Hz, rounds=6, p=p)
    for seed in SEEDS:
        r = sweep_circuit_universal(circ, shots=SHOTS, seed=seed, kinds=("bposd0",))
        for k, v in r.items():
            records.append(make_record("bb72_circuit", 6, k, p, seed, v))
        save()
        print(f"[bb72 d=6 p={p} seed={seed}] OSD-0 LER={r['bposd0']['ler']:.4f} "
              f"@ {r['bposd0']['us_per_shot']:.0f}us", flush=True)

save()
print(f"\nDONE. {len(records)} records -> {out}", flush=True)
