"""Multi-core parallel circuit-level BB sweep (Windows-spawn-safe).

A sweep is split into independent (p, seed-chunk) tasks run across processes. Each chunk uses a distinct
detector-sampler seed, so the chunks are statistically independent; the per-key logical error rate is
total-failures / total-shots. Worker and aggregator are module-level so multiprocessing can pickle them
under Windows 'spawn'. The launcher MUST guard with `if __name__ == "__main__":`.
"""
import numpy as np

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.decoders import bp_message_updates, make_decoder
from dcb.dem import dem_to_matrices

_BUILDERS = {"bb72": build_bb_72_12_6, "bb144": build_bb_144_12_12, "bb288": build_bb_288_12_18}


def worker(task):
    """Run one chunk. task: dict(key, builder, rounds, p, seed, shots, kind, osd_order, max_iter, ms).

    Optional task key "schedule" picks the BP message schedule; it defaults to ldpc's "parallel",
    so tasks built by the pre-existing runners behave exactly as before.

    Returns dict(key, shots, fails, ops, nonconv).
    """
    Hx, Hz = _BUILDERS[task["builder"]]()
    circ = build_bb_memory_circuit(Hx, Hz, rounds=task["rounds"], p=task["p"])
    dem = circ.detector_error_model(decompose_errors=False)
    H, L, pr = dem_to_matrices(dem)
    nnz = int(H.sum())
    syn, obs = circ.compile_detector_sampler(seed=task["seed"]).sample(
        shots=task["shots"], separate_observables=True)
    syn = syn.astype(np.uint8)
    dec = make_decoder(task["kind"], H, list(pr), max_iter=task["max_iter"],
                       osd_order=task["osd_order"], ms_scaling_factor=task["ms"],
                       schedule=task.get("schedule", "parallel"))
    fails = ops = nonconv = 0
    for i in range(task["shots"]):
        eh = dec.decode(syn[i]).astype(np.uint8)
        ops += bp_message_updates(dec, nnz)
        if not dec.converge:
            nonconv += 1
        if ((L @ eh) % 2 != obs[i]).any():
            fails += 1
    return {"key": task["key"], "shots": task["shots"], "fails": fails, "ops": ops, "nonconv": nonconv}


def aggregate_chunks(chunk_results):
    """Sum chunk counts per key -> {key: {ler, ops_per_shot, nonconverge_frac, shots}}."""
    acc = {}
    for r in chunk_results:
        a = acc.setdefault(r["key"], {"shots": 0, "fails": 0, "ops": 0, "nonconv": 0})
        for f in ("shots", "fails", "ops", "nonconv"):
            a[f] += r[f]
    out = {}
    for key, a in acc.items():
        out[key] = {"ler": a["fails"] / a["shots"], "ops_per_shot": a["ops"] / a["shots"],
                    "nonconverge_frac": a["nonconv"] / a["shots"], "shots": a["shots"]}
    return out


def make_tasks(builder, rounds, p, total_shots, chunk_shots, kind, tune, seed0=0):
    """Split a (builder, p) point into ceil(total/chunk) chunk-tasks with distinct seeds."""
    tasks, done, s = [], 0, seed0
    while done < total_shots:
        n = min(chunk_shots, total_shots - done)
        tasks.append({"key": (builder, rounds, kind, p), "builder": builder, "rounds": rounds, "p": p,
                      "seed": s, "shots": n, "kind": kind, "osd_order": tune["osd_order"],
                      "max_iter": tune["max_iter"], "ms": tune["ms_scaling_factor"]})
        done += n
        s += 1
    return tasks
