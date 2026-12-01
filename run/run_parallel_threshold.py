# Parallel circuit-level threshold run: resolve the d=6/12/18 crossing with multiprocessing.
# Per-code phases (bound RAM at d=18); incremental save; pooled LER over distinct-seed chunks.
# SMOKE=1 env -> tiny verification run. NW env -> worker count override.
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.analysis import binom_se
from dcb.parallel import make_tasks, worker
from dcb.provenance import make_record

# (builder, rounds, workers, [(p, total_shots, chunk_shots)])  - targets the crossing ~p=0.002-0.003.
PLAN = [
    ("bb72", 6, 12, [(0.0015, 8000, 1000), (0.0025, 8000, 1000)]),
    ("bb144", 12, 10, [(0.0015, 4000, 500), (0.002, 4000, 500), (0.0025, 4000, 500), (0.003, 4000, 500)]),
    ("bb288", 18, 8, [(0.002, 1600, 100), (0.0025, 1000, 100), (0.003, 640, 80)]),
]
if os.environ.get("SMOKE"):
    PLAN = [("bb144", 12, int(os.environ.get("NW", 8)), [(0.002, 200, 20)])]
KIND = "bposd0"


def select_run():
    """TUNE=circuit -> circuit-tuned ms=1.0 config, separate output, fresh seeds; else the default run."""
    if os.environ.get("TUNE") == "circuit":
        return "tuning_config_circuit.json", "results/threshold_parallel_ms1.json", 1000
    return "tuning_config.json", "results/threshold_parallel.json", 0


def main():
    from multiprocessing import Pool
    config_path, OUT, seed0 = select_run()
    with open(config_path) as f:
        TUNE_ALL = json.load(f)
    records, t_all = [], time.perf_counter()
    os.makedirs("results", exist_ok=True)
    for builder, rounds, nw, points in PLAN:
        c = TUNE_ALL[builder]
        tune = {"osd_order": c["osd_order"], "max_iter": c["max_iter"],
                "ms_scaling_factor": c["ms_scaling_factor"]}
        tasks = []
        for p, total, chunk in points:
            tasks += make_tasks(builder, rounds, p, total, chunk, KIND, tune, seed0=seed0)
        nw = int(os.environ.get("NW", nw))
        print(f"=== {builder} d={rounds}: {len(tasks)} chunks, "
              f"{sum(t['shots'] for t in tasks)} shots, {nw} workers ===", flush=True)
        acc = defaultdict(lambda: {"shots": 0, "fails": 0, "ops": 0, "nonconv": 0})
        t0 = time.perf_counter()
        with Pool(nw) as pool:
            for r in pool.imap_unordered(worker, tasks):
                a = acc[r["key"]]
                for fld in ("shots", "fails", "ops", "nonconv"):
                    a[fld] += r[fld]
        dt = time.perf_counter() - t0
        for key, a in sorted(acc.items()):
            _, _, kind, p = key
            m = {"ler": a["fails"] / a["shots"], "ops_per_shot": a["ops"] / a["shots"],
                 "nonconverge_frac": a["nonconv"] / a["shots"], "shots": a["shots"]}
            records.append(make_record(f"{builder}_circuit", rounds, kind, p, "pooled", m))
            print(f"  d={rounds} p={p}: LER={m['ler']:.4f}±{binom_se(m['ler'], a['shots']):.4f} "
                  f"(n={a['shots']}, {a['fails']} fails)", flush=True)
        with open(OUT, "w") as f:          # incremental save after each code phase
            json.dump(records, f, indent=1)
        print(f"  ({builder} phase: {dt/60:.1f} min)", flush=True)
    print(f"\nDONE in {(time.perf_counter()-t_all)/60:.1f} min -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
