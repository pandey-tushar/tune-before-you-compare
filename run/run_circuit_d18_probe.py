# d=18 circuit-level feasibility probe: FIRST [[288,12,18]] circuit-level data (6.6 s/shot, so low-stat).
# Completes the circuit-level d=6/12/18 family (preliminary). OSD-0, 1 seed. Saves incrementally.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_288_12_18
from dcb.provenance import make_record
from dcb.sweep import sweep_circuit_universal

Hx, Hz = build_bb_288_12_18()
records = []
os.makedirs("results", exist_ok=True)
out = os.path.join("results", "circuit_d18_probe.json")


def save():
    with open(out, "w") as f:
        json.dump(records, f, indent=1)


for p in (0.002, 0.003):
    circ = build_bb_memory_circuit(Hx, Hz, rounds=18, p=p)
    r = sweep_circuit_universal(circ, shots=80, seed=0, kinds=("bposd0",))
    v = r["bposd0"]
    records.append(make_record("bb288_circuit", 18, "bposd0", p, 0, v))
    save()
    print(f"[bb288 d=18 p={p}] OSD-0 LER={v['ler']:.4f} @ {v['us_per_shot']/1000:.1f} ms/shot (80sh)",
          flush=True)

save()
print(f"\nDONE. {len(records)} records -> {out}", flush=True)
