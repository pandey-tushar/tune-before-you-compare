# Frozen-tuning grid search (spec §5). Tunes (osd_order, ms_scaling) per code on HELD-OUT seed 99,
# selects by lowest LER with a cheaper-config tiebreak, freezes to tuning_config.json.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.sweep import sweep_code_capacity, sweep_surface_universal
from dcb.tuning import select_config

TUNE_SEED = 99                       # held out from the reported seeds {0,1,2}
MAX_ITER = 60
GRID = [(o, ms) for o in (7, 10, 20) for ms in (0.625, 1.0)]
# (p, shots) at a near-threshold operating point, well-resolved.
SURF = {3: (0.006, 3000), 5: (0.006, 2000), 7: (0.006, 1000)}
BB = {"bb72": (build_bb_72_12_6, 0.03, 4000),
      "bb144": (build_bb_144_12_12, 0.03, 4000),
      "bb288": (build_bb_288_12_18, 0.03, 4000)}

config = {}
report = ["# TUNING PROTOCOL - frozen decoder hyperparameters (spec §5)", "",
          f"Grid: osd_order ∈ {{7,10,20}} × ms_scaling ∈ {{0.625,1.0}}, max_iter={MAX_ITER}. "
          f"Tuned on **held-out seed {TUNE_SEED}** (disjoint from reported seeds 0-2), at a near-threshold "
          "operating point, on the BP+OSD-cs decoder. Selection: lowest LER, ties (within 1 binomial SE) "
          "broken toward the cheaper config (lower osd_order, then max_iter).", ""]


def tune(label, run_one, p, shots):
    res = []
    for o, ms in GRID:
        ler = run_one(o, ms)
        res.append({"config": {"osd_order": o, "max_iter": MAX_ITER, "ms_scaling_factor": ms},
                    "ler": ler, "shots": shots})
    chosen = select_config(res)
    config[label] = chosen
    report.append(f"## {label} (p={p}, {shots} shots/config, seed {TUNE_SEED})")
    report.append("")
    report.append("| osd_order | ms_scaling | LER |")
    report.append("|---|---|---|")
    for r in res:
        mark = " ← chosen" if r["config"] == chosen else ""
        report.append(f"| {r['config']['osd_order']} | {r['config']['ms_scaling_factor']} "
                       f"| {r['ler']:.4f}{mark} |")
    report.append("")
    report.append(f"**Frozen:** osd_order={chosen['osd_order']}, max_iter={chosen['max_iter']}, "
                  f"ms_scaling={chosen['ms_scaling_factor']}.")
    report.append("")
    print(f"{label}: chosen {chosen}")


for d, (p, shots) in SURF.items():
    tune(f"surface_{d}", lambda o, ms, d=d, p=p, shots=shots:
         sweep_surface_universal(d, p, shots, TUNE_SEED, kinds=("bposd_cs",),
                                 max_iter=MAX_ITER, osd_order=o, ms_scaling_factor=ms)["bposd_cs"]["ler"],
         p, shots)

for label, (builder, p, shots) in BB.items():
    Hx, Hz = builder()
    tune(label, lambda o, ms, Hx=Hx, Hz=Hz, p=p, shots=shots:
         sweep_code_capacity(Hx, Hz, p, shots, TUNE_SEED, kinds=("bposd_cs",),
                             max_iter=MAX_ITER, osd_order=o, ms_scaling_factor=ms)["bposd_cs"]["ler"],
         p, shots)

with open("tuning_config.json", "w") as f:
    json.dump(config, f, indent=1)
with open("TUNING_PROTOCOL.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")
print("wrote tuning_config.json, TUNING_PROTOCOL.md")
