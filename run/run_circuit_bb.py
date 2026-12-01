# Circuit-level BB [[72,12,6]] memory experiment (Phase 3). Decodes the circuit-level DEM with the
# universal frontier; emits provenance-stamped results. Larger BB distances are compute-bound (skip).
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6
from dcb.provenance import make_record
from dcb.sweep import sweep_circuit_universal

ROUNDS = 6                      # = d
SEEDS = [0, 1]
# cheap universal decoders, full p-sweep; per-p shots sized to the LER (lower p => more shots).
MAIN_KINDS = ("bp", "bposd0", "bplsd")
MAIN = {0.001: 1500, 0.002: 800, 0.003: 600}
# BP+OSD-cs is ~10x slower at 432 detectors - sample only a cost/accuracy point, reduced shots.
CS_POINTS = {0.002: 150, 0.003: 150}

Hx, Hz = build_bb_72_12_6()
records = []
os.makedirs("results", exist_ok=True)
out = os.path.join("results", "circuit_bb.json")


def save():
    with open(out, "w") as f:
        json.dump(records, f, indent=1)


for p, shots in MAIN.items():
    circ = build_bb_memory_circuit(Hx, Hz, rounds=ROUNDS, p=p)
    acc = {k: [] for k in MAIN_KINDS}
    for seed in SEEDS:
        r = sweep_circuit_universal(circ, shots=shots, seed=seed, kinds=MAIN_KINDS)
        for k, v in r.items():
            records.append(make_record("bb72_circuit", 6, k, p, seed, v))
            acc[k].append(v["ler"])
        save()
    line = " ".join(f"{k}={sum(acc[k]) / len(acc[k]):.4f}" for k in MAIN_KINDS)
    print(f"[bb72 circuit p={p}] {shots}sh x{len(SEEDS)}seeds  LER: {line}")

for p, shots in CS_POINTS.items():
    circ = build_bb_memory_circuit(Hx, Hz, rounds=ROUNDS, p=p)
    r = sweep_circuit_universal(circ, shots=shots, seed=0, kinds=("bposd_cs",))
    v = r["bposd_cs"]
    records.append(make_record("bb72_circuit", 6, "bposd_cs", p, 0, v))
    save()
    print(f"[bb72 circuit p={p}] BP+OSD-cs LER={v['ler']:.4f} @ {v['us_per_shot']:.0f} us/shot ({shots}sh)")

save()
print(f"\nDONE. {len(records)} records -> {out}")
