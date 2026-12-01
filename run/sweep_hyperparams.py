# Broad hyperparameter grid: the paper's tuning claim rests on a one-axis ms sweep, so
# this sweeps ms x OSD order x BP max-iter x BP schedule x code x noise substrate on >=5 seeds, which is
# what a reader needs to see before believing the ms axis is the one that flips conclusions.
# Per-cell checkpointing into results/sweep_hyperparams.json, so a long run resumes where it stopped.
#
# Surface code-capacity cells are absent on purpose: dcb builds the surface code only as a stim circuit
# (dcb.sweep._surface_dem), it has no surface parity-check constructor, and inventing one here would put
# an unsourced code into the benchmark. Surface therefore contributes circuit-level cells only.
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.provenance import make_record
from dcb.sweep import sweep_circuit_universal, sweep_code_capacity, sweep_surface_universal

OUT = "results/sweep_hyperparams.json"
KIND = "bposd_cs"               # one decoder family; OSD order is a swept axis, not a separate kind

MS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
OSD_ORDERS = [0, 7, 10]
MAX_ITERS = [20, 50, 100]
SCHEDULES = ["serial", "parallel"]
CODES = ["surface_3", "surface_5", "surface_7", "bb72", "bb144", "bb288"]
NOISES = ["codecap", "circuit"]
SEEDS = [0, 1, 2, 3, 4]

# family -> (builder, distance, rounds). Surface entries carry no builder: stim generates them.
BB = {"bb72": (build_bb_72_12_6, 6, 6), "bb144": (build_bb_144_12_12, 12, 12),
      "bb288": (build_bb_288_12_18, 18, 18)}
SURFACE_D = {"surface_3": 3, "surface_5": 5, "surface_7": 7}

# Reference physical error rates, each taken from the existing runner that owns that substrate:
# surface circuit-level 0.006 (run_frontier.py), BB code-capacity 0.03 (run_mssweep_multiseed.py),
# BB circuit-level 0.002 (run_circuit_mssweep.py).
REF_P = {("surface_3", "circuit"): 0.006, ("surface_5", "circuit"): 0.006,
         ("surface_7", "circuit"): 0.006,
         ("bb72", "codecap"): 0.03, ("bb144", "codecap"): 0.03, ("bb288", "codecap"): 0.03,
         ("bb72", "circuit"): 0.002, ("bb144", "circuit"): 0.002, ("bb288", "circuit"): 0.002}

# Shots per cell, scaled by the measured per-shot cost of each substrate (BB circuit-level at d=12 runs
# tens of seconds per shot under osd_cs, so it gets a token budget; see the compute note in the README).
SHOTS = {("surface_3", "circuit"): 4000, ("surface_5", "circuit"): 2000,
         ("surface_7", "circuit"): 400,
         ("bb72", "codecap"): 4000, ("bb144", "codecap"): 4000, ("bb288", "codecap"): 2000,
         ("bb72", "circuit"): 200, ("bb144", "circuit"): 50, ("bb288", "circuit"): 20}

SMOKE = dict(ms=[0.5, 1.0], osd_order=[0], max_iter=[20], schedule=SCHEDULES,
             code=["surface_3", "bb72"], noise=NOISES, seed=[0, 1], shots=8)


def supported(code, noise):
    """Cells the repo's constructors can actually produce (see the header note on surface code-capacity)."""
    return noise == "circuit" or code in BB


def cell_key(r):
    """Checkpoint identity of a record: everything that defines one grid cell."""
    m = r["metrics"]
    return (r["family"], r["distance"], r["p"], r["seed"], m["ms_scaling"], m["osd_order"],
            m["max_iter"], m["schedule"], m["shots"])


def run_cell(code, noise, p, shots, seed, ms, osd_order, max_iter, schedule):
    """One grid cell. Returns the metrics dict from the substrate's sweep function."""
    tune = dict(max_iter=max_iter, osd_order=osd_order, ms_scaling_factor=ms, schedule=schedule)
    if code in SURFACE_D:
        return sweep_surface_universal(SURFACE_D[code], p, shots, seed, kinds=(KIND,), **tune)[KIND]
    builder, _, rounds = BB[code]
    Hx, Hz = builder()
    if noise == "codecap":
        return sweep_code_capacity(Hx, Hz, p=p, shots=shots, seed=seed, kinds=(KIND,), **tune)[KIND]
    circ = build_bb_memory_circuit(Hx, Hz, rounds=rounds, p=p)
    return sweep_circuit_universal(circ, shots, seed, kinds=(KIND,), **tune)[KIND]


def build_grid(args):
    """Expand the (filtered) axes into cells, cheapest substrate first so a partial run is still useful."""
    cells = []
    for code in args.code:
        for noise in args.noise:
            if not supported(code, noise):
                continue
            p = REF_P[(code, noise)]
            shots = args.shots if args.shots else SHOTS[(code, noise)]
            for ms in args.ms:
                for osd_order in args.osd_order:
                    for max_iter in args.max_iter:
                        for schedule in args.schedule:
                            for seed in args.seed:
                                cells.append(dict(code=code, noise=noise, p=p, shots=shots, seed=seed,
                                                  ms=ms, osd_order=osd_order, max_iter=max_iter,
                                                  schedule=schedule))
    cells.sort(key=lambda c: SHOTS[(c["code"], c["noise"])] * -1)
    return cells


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end check: 2 ms values, 2 codes, 8 shots per cell")
    ap.add_argument("--shots", type=int, default=0, help="override the per-substrate shot budget")
    ap.add_argument("--ms", type=float, nargs="+", default=MS)
    ap.add_argument("--osd-order", type=int, nargs="+", default=OSD_ORDERS, dest="osd_order")
    ap.add_argument("--max-iter", type=int, nargs="+", default=MAX_ITERS, dest="max_iter")
    ap.add_argument("--schedule", nargs="+", choices=SCHEDULES, default=SCHEDULES)
    ap.add_argument("--code", nargs="+", choices=CODES, default=CODES)
    ap.add_argument("--noise", nargs="+", choices=NOISES, default=NOISES)
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint and start over")
    args = ap.parse_args()
    if args.smoke:
        # --smoke only fills axes the caller did not pin, so "--smoke --code bb144" stays a bb144 run
        for k, v in SMOKE.items():
            if "--" + k.replace("_", "-") not in sys.argv:
                setattr(args, k, v)
    return args


if __name__ == "__main__":
    args = parse_args()
    os.makedirs("results", exist_ok=True)
    records = []
    if os.path.exists(args.out) and not args.fresh:
        with open(args.out) as f:
            records = json.load(f)
    done = {cell_key(r) for r in records}
    cells = build_grid(args)
    print(f"{len(cells)} grid cells ({len(done)} already in {args.out})", flush=True)

    t_start = time.perf_counter()
    for i, c in enumerate(cells, 1):
        family = f"{c['code'].split('_')[0]}_{c['noise']}_hypergrid"
        distance = SURFACE_D.get(c["code"]) or BB[c["code"]][1]
        key = (family, distance, c["p"], c["seed"], c["ms"], c["osd_order"], c["max_iter"],
               c["schedule"], c["shots"])
        if key in done:
            continue
        m = run_cell(c["code"], c["noise"], c["p"], c["shots"], c["seed"], c["ms"],
                     c["osd_order"], c["max_iter"], c["schedule"])
        metrics = {**m, "ms_scaling": c["ms"], "osd_order": c["osd_order"],
                   "max_iter": c["max_iter"], "schedule": c["schedule"], "noise": c["noise"]}
        records.append(make_record(family, distance, KIND, c["p"], c["seed"], metrics))
        done.add(key)
        with open(args.out, "w") as f:          # checkpoint after every cell
            json.dump(records, f, indent=1)
        print(f"  [{i}/{len(cells)}] {c['code']}/{c['noise']} ms={c['ms']} osd={c['osd_order']} "
              f"iter={c['max_iter']} {c['schedule']} seed={c['seed']}: LER={m['ler']:.4f} "
              f"nonconv={m['nonconverge_frac']:.2f} ({m['us_per_shot']:.0f} us/shot)", flush=True)

    print(f"DONE. {len(records)} records -> {args.out} "
          f"({time.perf_counter() - t_start:.1f}s this pass)", flush=True)
