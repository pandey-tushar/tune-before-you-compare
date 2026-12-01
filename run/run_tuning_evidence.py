# Evidence for the tuning claim (workflow P12-P14):
# (1) default ms=1.0 records (surface BP+OSD-cs d=3/5/7; BB code-capacity d=6/12/18) for a default-vs-fair
#     comparison, since the frontier holds only ms=0.625; (2) a finer ms-scaling sweep (0.3..1.0) on
#     held-out seed 99 for the BB codes (and surface d=3/5) to turn the 2-point contrast into a curve.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.provenance import make_record
from dcb.sweep import sweep_code_capacity, sweep_surface_universal

BB = [("bb72", build_bb_72_12_6, 6), ("bb144", build_bb_144_12_12, 12), ("bb288", build_bb_288_12_18, 18)]
records = []
os.makedirs("results", exist_ok=True)
OUT = "results/tuning_evidence.json"


def save():
    with open(OUT, "w") as f:
        json.dump(records, f, indent=1)


# (1) DEFAULT ms=1.0 vs the frozen tuned ms=0.625, for the default-vs-fair table/figure.
# BB code-capacity (cheap): all 3 distances, the swept p-grid, 3 seeds.
print("=== default ms=1.0 BB code-capacity ===", flush=True)
for label, builder, dist in BB:
    Hx, Hz = builder()
    for p in (0.01, 0.02, 0.03, 0.05):
        for seed in (0, 1, 2):
            r = sweep_code_capacity(Hx, Hz, p=p, shots=4000, seed=seed,
                                    osd_order=7, max_iter=60, ms_scaling_factor=1.0)
            for k, v in r.items():
                records.append(make_record(f"{label}_default", dist, k, p, seed, v))
        save()
    print(f"  {label} done", flush=True)

# Surface BP+OSD-cs at default ms=1.0, d=3/5/7 (d=7 is the slow part).
print("=== default ms=1.0 surface BP+OSD-cs ===", flush=True)
for d, shots in ((3, 3000), (5, 2000), (7, 1500)):
    for seed in (0, 1, 2):
        r = sweep_surface_universal(d, 0.006, shots, seed, kinds=("bposd_cs",),
                                    osd_order=7, max_iter=60, ms_scaling_factor=1.0)
        for k, v in r.items():
            records.append(make_record("surface_default", d, k, 0.006, seed, v))
    save()
    print(f"  surface d={d} done", flush=True)

# (2) FINER ms sweep on held-out seed 99 (disjoint from 0,1,2). BB at p=0.03; surface d=3/5 at p=0.006.
print("=== finer ms sweep (held-out seed 99) ===", flush=True)
MS = [0.3, 0.4, 0.5, 0.625, 0.7, 0.8, 0.9, 1.0]
for label, builder, dist in BB:
    Hx, Hz = builder()
    for ms in MS:
        r = sweep_code_capacity(Hx, Hz, p=0.03, shots=4000, seed=99,
                                osd_order=7, max_iter=60, ms_scaling_factor=ms)
        records.append(make_record(f"{label}_mssweep", dist, "bposd_cs", 0.03, 99,
                                    {**r["bposd_cs"], "ms_scaling": ms}))
    save()
    print(f"  {label} sweep done", flush=True)
for d, shots in ((3, 3000), (5, 2000)):
    for ms in MS:
        r = sweep_surface_universal(d, 0.006, shots, 99, kinds=("bposd_cs",),
                                    osd_order=7, max_iter=60, ms_scaling_factor=ms)
        records.append(make_record("surface_mssweep", d, "bposd_cs", 0.006, 99,
                                    {**r["bposd_cs"], "ms_scaling": ms}))
    save()
    print(f"  surface d={d} sweep done", flush=True)

save()
print(f"\nDONE. {len(records)} records -> {OUT}", flush=True)
