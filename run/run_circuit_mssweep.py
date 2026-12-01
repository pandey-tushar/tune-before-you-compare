# Circuit-level min-sum tuning curve for [[72,12,6]] (d=6 rounds), to test whether the optimal scaling is
# regime-dependent. Code-capacity wants ms ~0.5 (1.0 is catastrophic); the probe showed 1.0 beats 0.625 at
# circuit level. This sweeps the curve at circuit level to locate the optimum. Multi-core (Windows-spawn).
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.parallel import worker, aggregate_chunks
from dcb.provenance import make_record

MS = [0.5, 0.625, 0.75, 0.875, 1.0]
PS = [0.002, 0.003]
TOTAL, CHUNK = 2400, 400


def build_tasks():
    tasks = []
    for p in PS:
        for ms in MS:
            done, s = 0, 0
            while done < TOTAL:
                n = min(CHUNK, TOTAL - done)
                tasks.append({"key": (p, ms), "builder": "bb72", "rounds": 6, "p": p, "seed": s,
                              "shots": n, "kind": "bposd0", "osd_order": 0, "max_iter": 60, "ms": ms})
                done += n
                s += 1
    return tasks


if __name__ == "__main__":
    tasks = build_tasks()
    print(f"{len(tasks)} chunk-tasks, {len(MS)}x{len(PS)} (ms,p) points, {TOTAL} shots each", flush=True)
    with Pool(processes=5) as pool:
        results = pool.map(worker, tasks)
    agg = aggregate_chunks(results)
    records = []
    for (p, ms), v in sorted(agg.items()):
        records.append(make_record("bb72_circuit_mssweep", 6, "bposd0", p, "chunks",
                                   {**v, "ms_scaling": ms}))
        print(f"  p={p} ms={ms}: LER={v['ler']:.4f} (n={v['shots']}) nonconv={v['nonconverge_frac']:.2f}",
              flush=True)
    json.dump(records, open("results/circuit_mssweep.json", "w"), indent=1)
    print(f"DONE -> results/circuit_mssweep.json", flush=True)
