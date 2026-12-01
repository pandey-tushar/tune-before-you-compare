# Frontier runner: universal-decoder cost/accuracy across surface (MWPM baseline) and BB QLDPC.
# Emits provenance-stamped JSON to results/ and prints live tables. Single-machine staged config.
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.decoders import UNIVERSAL_KINDS
from dcb.provenance import make_record
from dcb.sweep import sweep_code_capacity, sweep_surface_mwpm, sweep_surface_universal

with open("tuning_config.json") as f:
    TUNE = json.load(f)   # per-code frozen {osd_order, max_iter, ms_scaling_factor} (run/tune.py)


def tkw(key):
    c = TUNE[key]
    return dict(osd_order=c["osd_order"], max_iter=c["max_iter"],
                ms_scaling_factor=c["ms_scaling_factor"])


SEEDS = [0, 1, 2]
BB_PS = [0.01, 0.02, 0.03, 0.05]
# More shots in the low-p threshold region so the [[144]]<[[72]] crossing clears noise (review M1).
BB_SHOTS_BY_P = {0.01: 20000, 0.02: 8000, 0.03: 4000, 0.05: 4000}
SURF_D = [3, 5, 7]
SURF_P = 0.006
SURF_MWPM_SHOTS = 20000
# Raised d=5/7 so the universal-vs-MWPM accuracy comparison is better powered (review pass 2).
SURF_UNIV_SHOTS = {3: 4000, 5: 2000, 7: 1500}

records = []
os.makedirs("results", exist_ok=True)
out_path = os.path.join("results", "frontier.json")


def save():
    with open(out_path, "w") as f:
        json.dump(records, f, indent=1)


def emit(family, distance, decoder, p, seed, metrics):
    records.append(make_record(family, distance, decoder, p, seed, metrics))


print("=" * 72)
print("BB QLDPC code-capacity frontier (MWPM categorically inapplicable here)")
print("=" * 72)
for label, builder, dist in [("bb72", build_bb_72_12_6, 6), ("bb144", build_bb_144_12_12, 12),
                             ("bb288", build_bb_288_12_18, 18)]:
    Hx, Hz = builder()
    for p in BB_PS:
        agg = {}
        for seed in SEEDS:
            r = sweep_code_capacity(Hx, Hz, p=p, shots=BB_SHOTS_BY_P[p], seed=seed, **tkw(label))
            for k, v in r.items():
                emit(label, dist, k, p, seed, v)
                agg.setdefault(k, []).append(v["ler"])
        save()
        means = {k: sum(v) / len(v) for k, v in agg.items()}
        line = " ".join(f"{k}={means[k]:.3f}" for k in UNIVERSAL_KINDS)
        print(f"  [{label} d={dist}] p={p:<5}  LER(mean/{len(SEEDS)}seeds): {line}")

print("=" * 72)
print("Surface circuit-level frontier (MWPM is the cheap, applicable baseline)")
print("=" * 72)
for d in SURF_D:
    mler = []
    for seed in SEEDS:
        rm = sweep_surface_mwpm(d, SURF_P, SURF_MWPM_SHOTS, seed)
        emit("surface", d, "mwpm", SURF_P, seed, rm)
        mler.append(rm["ler"])
    save()
    print(f"  [surface d={d}] MWPM LER={sum(mler)/len(mler):.4f}  "
          f"({rm['us_per_shot']:.2f} us/shot)")
    for seed in SEEDS:
        ru = sweep_surface_universal(d, SURF_P, SURF_UNIV_SHOTS[d], seed, **tkw(f"surface_{d}"))
        for k, v in ru.items():
            emit("surface", d, k, SURF_P, seed, v)
        save()
    # print last-seed universal snapshot for this d
    snap = " ".join(f"{k}={ru[k]['ler']:.4f}/{ru[k]['us_per_shot']:.0f}us" for k in UNIVERSAL_KINDS)
    print(f"               universal (LER/us): {snap}")

save()
print(f"\nDONE. {len(records)} records -> {out_path}")
