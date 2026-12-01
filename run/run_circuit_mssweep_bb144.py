# Confirm the circuit-level min-sum reversal on a SECOND code family. The [[72,12,6]]
# circuit sweep showed the optimum is ms=1.0 (the default), opposite of code-capacity. Here we check whether
# the same reversal holds at circuit level for the gross code [[144,12,12]] (d=12, 12 rounds). Multi-core.
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dcb.parallel import worker, aggregate_chunks
from dcb.provenance import make_record

MS = [0.5, 0.625, 1.0]
PS = [0.002, 0.003]
TOTAL, CHUNK = 500, 100


def build_tasks():
    tasks = []
    for p in PS:
        for ms in MS:
            done, s = 0, 0
            while done < TOTAL:
                n = min(CHUNK, TOTAL - done)
                tasks.append({"key": (p, ms), "builder": "bb144", "rounds": 12, "p": p, "seed": s,
                              "shots": n, "kind": "bposd0", "osd_order": 0, "max_iter": 60, "ms": ms})
                done += n
                s += 1
    return tasks


if __name__ == "__main__":
    tasks = build_tasks()
    print(f"{len(tasks)} chunk-tasks, bb144 circuit-level d=12, {len(MS)}x{len(PS)} points, {TOTAL} shots each",
          flush=True)
    with Pool(processes=5) as pool:
        results = pool.map(worker, tasks)
    agg = aggregate_chunks(results)
    records = []
    for (p, ms), v in sorted(agg.items()):
        records.append(make_record("bb144_circuit_mssweep", 12, "bposd0", p, "chunks", {**v, "ms_scaling": ms}))
        print(f"  p={p} ms={ms}: LER={v['ler']:.4f} (n={v['shots']}) nonconv={v['nonconverge_frac']:.2f}",
              flush=True)
    json.dump(records, open("results/circuit_mssweep_bb144.json", "w"), indent=1)
    # reversal check: is ms=1.0 better than ms=0.625 (the code-capacity value)?
    for p in PS:
        d = {ms: v["ler"] for (pp, ms), v in agg.items() if pp == p}
        print(f"  REVERSAL p={p}: ms=1.0 LER {d.get(1.0):.4f} vs ms=0.625 LER {d.get(0.625):.4f} -> "
              f"{'1.0 better (reversal holds)' if d.get(1.0,9) < d.get(0.625,9) else 'no reversal'}", flush=True)
    print("wrote results/circuit_mssweep_bb144.json", flush=True)
