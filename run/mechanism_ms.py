# Mechanism behind the min-sum scaling effect: WHY does ms decide the outcome on large
# BB codes when it barely moves the surface code? The ldpc library exposes only the final posterior LLRs
# (dec.log_prob_ratios), not the per-iteration messages, so the min-sum update loop is reimplemented in
# numpy here and validated against BpDecoder on small cases before any of its numbers are used.
#
# Three mechanism probes per (system, ms): (1) how the check-to-var message magnitudes grow and saturate
# per iteration, (2) how often BP fails to converge and OSD has to rescue the shot, and (3) how close the
# stuck shots are to a valid solution, which is the trapped-set / degenerate-low-weight-class signature.
#
# The numpy loop implements the PARALLEL (flooding) schedule only, which is ldpc's default and the schedule
# every existing result in this repo used. Serial-schedule internals are out of scope for this script.
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18
from dcb.decoders import make_decoder
from dcb.dem import dem_to_matrices
from dcb.gf2 import gf2_rref, in_rowspace
from dcb.provenance import make_record
from dcb.sweep import _surface_dem

OUT = "results/mechanism_ms.json"
MS = [0.6, 1.0]
MAX_ITER = 60
# "Saturated" = a message carrying more confidence than the channel evidence it was built from, i.e.
# |m| >= SAT_MULT x (median channel LLR). Measured in absolute nats this threshold never fires (on
# [[144,12,12]] at p=0.03 the 90th percentile tops out near 8.5), so it is defined relative to the
# channel: that is the scale on which normalized min-sum (ms < 1) does its damping.
SAT_MULT = 2.0
LOW_RESID = 4         # unsatisfied checks left on a stuck shot; few = trapped next to a valid solution
OSC_WINDOW = 10       # trailing iterations searched for bits that keep flipping (trapped-set proxy)

BB = {"bb72": (build_bb_72_12_6, 6, 6), "bb144": (build_bb_144_12_12, 12, 12),
      "bb288": (build_bb_288_12_18, 18, 18)}
# Reference p per substrate, same values the existing runners use (see run/sweep_hyperparams.py).
P_CODECAP, P_BB_CIRCUIT, P_SURFACE = 0.03, 0.002, 0.006
SYSTEMS = ["bb72_codecap", "bb144_codecap", "bb288_codecap", "bb72_circuit", "bb144_circuit",
           "surface_3_circuit", "surface_5_circuit", "surface_7_circuit"]
# Default pair: the BB code where the ms cliff was measured, plus a surface control. The control is
# circuit-level because dcb builds the surface code only as a stim circuit and has no surface
# parity-check constructor, so the two systems are NOT matched in noise model. What the control is for
# is the structural contrast (check degree, duplicate columns, message growth), not a LER comparison.
DEFAULT_SYSTEMS = ["bb144_codecap", "surface_5_circuit"]
SMOKE = dict(systems=["bb72_codecap", "surface_3_circuit"], ms=[0.6, 1.0], shots=40,
             max_iter=20, validate_shots=50)


def load_system(name, seed, shots):
    """Return (H, priors, syndromes, checker, distance, p) for one system.

    `checker(i, ehat) -> bool` says whether that correction succeeded on shot i, using the failure
    definition each substrate already uses in dcb.sweep (rowspace membership / observable match).
    """
    if name.startswith("surface"):
        d = int(name.split("_")[1])
        circ, dem = _surface_dem(d, P_SURFACE, decompose=False)
        H, L, pr = dem_to_matrices(dem)
        syn, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots,
                                                                  separate_observables=True)
        return H, pr, syn.astype(np.uint8), lambda i, eh: int((L @ eh % 2)[0]) == obs[i, 0], d, P_SURFACE
    label, noise = name.rsplit("_", 1)
    builder, distance, rounds = BB[label]
    Hx, Hz = builder()
    if noise == "circuit":
        circ = build_bb_memory_circuit(Hx, Hz, rounds=rounds, p=P_BB_CIRCUIT)
        H, L, pr = dem_to_matrices(circ.detector_error_model(decompose_errors=False))
        syn, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots,
                                                                  separate_observables=True)
        return (H, pr, syn.astype(np.uint8), lambda i, eh: not ((L @ eh) % 2 != obs[i]).any(),
                distance, P_BB_CIRCUIT)
    rng = np.random.default_rng(seed)
    n = Hx.shape[1]
    E = (rng.random((shots, n)) < P_CODECAP).astype(np.uint8)
    syn = (E @ Hx.T % 2).astype(np.uint8)
    basis, piv = gf2_rref(Hz)
    return (Hx, np.full(n, P_CODECAP), syn,
            lambda i, eh: in_rowspace(E[i] ^ eh, basis, piv), distance, P_CODECAP)


def tanner_structure(H):
    """Cheap structural descriptors of the Tanner graph that the mechanism story rests on."""
    cols, rows = H.sum(axis=0), H.sum(axis=1)
    _, counts = np.unique(np.asarray(H).T, axis=0, return_counts=True)
    return {"checks": int(H.shape[0]), "vars": int(H.shape[1]),
            "mean_col_weight": float(cols.mean()), "mean_row_weight": float(rows.mean()),
            "duplicate_col_frac": float(1.0 - len(counts) / H.shape[1])}


class MinSum:
    """Normalized min-sum BP (parallel schedule) with the per-iteration internals exposed.

    Edge-list representation: one entry per nonzero of H, so the message arrays stay O(nnz) instead of
    O(checks x vars), which is what makes the circuit-level DEMs tractable here.
    """

    def __init__(self, H, priors, max_iter):
        rows, cols = np.nonzero(H)
        order = np.argsort(rows, kind="stable")
        self.rows, self.cols = rows[order], cols[order]
        self.nr, self.nv, self.ne = H.shape[0], H.shape[1], len(rows)
        self.counts = np.bincount(self.rows, minlength=self.nr)
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.nz = self.counts > 0
        self.arange = np.arange(self.ne)
        pr = np.clip(np.asarray(priors, float), 1e-12, 1 - 1e-12)
        self.llr = np.log((1 - pr) / pr)
        self.sat_thresh = float(SAT_MULT * np.median(self.llr))
        self.max_iter = max_iter

    def _syndrome(self, hard):
        return np.bincount(self.rows, weights=hard[self.cols].astype(float),
                           minlength=self.nr).astype(np.int64) % 2

    def decode(self, s, alpha):
        """Decode one syndrome. Returns (hard, converged, iters, per-iteration stats)."""
        s = s.astype(np.int64)
        srow = np.where(s[self.rows] == 1, -1.0, 1.0)
        m_cv = np.zeros(self.ne)
        stats, recent = [], []
        hard = np.zeros(self.nv, np.uint8)
        for it in range(1, self.max_iter + 1):
            tot = self.llr + np.bincount(self.cols, weights=m_cv, minlength=self.nv)
            m_vc = tot[self.cols] - m_cv
            a = np.abs(m_vc)
            min1 = np.full(self.nr, np.inf)
            min1[self.nz] = np.minimum.reduceat(a, self.starts[self.nz])
            hit = np.flatnonzero(a == np.repeat(min1, self.counts))
            first = np.zeros(self.nr, np.int64)
            first[self.rows[hit][::-1]] = hit[::-1]      # last write wins, so this is the first hit
            b = a.copy()
            b[first[self.nz]] = np.inf
            min2 = np.full(self.nr, np.inf)
            min2[self.nz] = np.minimum.reduceat(b, self.starts[self.nz])
            negs = np.bincount(self.rows, weights=(m_vc < 0).astype(float),
                               minlength=self.nr).astype(np.int64)
            excl = (1.0 - 2.0 * (negs % 2))[self.rows] * np.where(m_vc < 0, -1.0, 1.0)
            mag = np.where(self.arange == first[self.rows], min2[self.rows], min1[self.rows])
            m_cv = alpha * excl * srow * mag
            post = self.llr + np.bincount(self.cols, weights=m_cv, minlength=self.nv)
            prev = hard
            hard = (post <= 0).astype(np.uint8)
            am = np.abs(m_cv)
            unsat = int((self._syndrome(hard) != s).sum())
            stats.append({"iter": it, "mean_abs_msg": float(am.mean()),
                          "p90_abs_msg": float(np.percentile(am, 90)),
                          "sat_frac": float((am >= self.sat_thresh).mean()),
                          "flip_frac": float((hard != prev).mean()), "unsat_checks": unsat})
            recent.append(hard)
            if unsat == 0:
                return hard, True, it, stats
        osc = np.stack(recent[-OSC_WINDOW:])
        osc_frac = float(((osc[1:] != osc[:-1]).sum(axis=0) >= 2).mean()) if len(osc) > 1 else 0.0
        stats[-1]["oscillating_var_frac"] = osc_frac
        return hard, False, self.max_iter, stats


def validate(shots, max_iter):
    """Check the numpy loop against ldpc BpDecoder on a small code, before trusting its internals.

    Reports agreement on all shots and on the shots where both agree the decoding converged; only the
    latter is a fair test, since the output of a non-converged BP run is not defined by the algorithm.
    """
    Hx, _ = build_bb_72_12_6()
    n = Hx.shape[1]
    rng = np.random.default_rng(7)
    ms = MinSum(Hx, np.full(n, P_CODECAP), max_iter)
    out = []
    for alpha in (0.5, 0.625, 1.0):
        dec = make_decoder("bp", Hx, [P_CODECAP] * n, max_iter=max_iter,
                           ms_scaling_factor=alpha, schedule="parallel")
        agree = both = both_agree = 0
        for _ in range(shots):
            e = (rng.random(n) < P_CODECAP).astype(np.uint8)
            s = (Hx @ e % 2).astype(np.uint8)
            lib = dec.decode(s).astype(np.uint8)
            hard, conv, _, _ = ms.decode(s, alpha)
            same = bool(np.array_equal(hard, lib))
            agree += same
            if conv and bool(dec.converge):
                both += 1
                both_agree += same
        out.append({"ms_scaling": alpha, "shots": shots, "agree_frac": agree / shots,
                    "both_converged": both,
                    "agree_frac_converged": both_agree / both if both else None})
        print(f"  validate ms={alpha}: agree {agree/shots:.3f} overall, "
              f"{(both_agree/both if both else float('nan')):.3f} on both-converged "
              f"({both}/{shots} shots)", flush=True)
    return out


def library_rescue(H, priors, syn, checker, alpha, max_iter, osd_order):
    """How often BP alone fails and OSD saves the shot. Uses the library decoders, not the numpy loop."""
    bp = make_decoder("bp", H, list(priors), max_iter=max_iter, ms_scaling_factor=alpha,
                      schedule="parallel")
    osd = make_decoder("bposd_cs", H, list(priors), max_iter=max_iter, osd_order=osd_order,
                       ms_scaling_factor=alpha, schedule="parallel")
    bp_fail = osd_fail = rescued = nonconv = 0
    for i in range(syn.shape[0]):
        ok_bp = checker(i, bp.decode(syn[i]).astype(np.uint8))
        nonconv += int(not bp.converge)
        ok_osd = checker(i, osd.decode(syn[i]).astype(np.uint8))
        bp_fail += int(not ok_bp)
        osd_fail += int(not ok_osd)
        rescued += int((not ok_bp) and ok_osd)
    n = syn.shape[0]
    return {"bp_ler": bp_fail / n, "bposd_ler": osd_fail / n, "bp_nonconverge_frac": nonconv / n,
            "osd_rescue_frac": rescued / bp_fail if bp_fail else None, "shots": n}


def probe(name, alpha, shots, seed, max_iter, osd_order):
    """One (system, ms) mechanism cell."""
    H, priors, syn, checker, distance, p = load_system(name, seed, shots)
    ms = MinSum(H, priors, max_iter)
    per_iter, nonconv, osc, resid, low_resid = {}, 0, [], [], 0
    for i in range(shots):
        hard, conv, _, stats = ms.decode(syn[i], alpha)
        for st in stats:
            acc = per_iter.setdefault(st["iter"], {"n": 0, "mean_abs_msg": 0.0, "p90_abs_msg": 0.0,
                                                   "sat_frac": 0.0, "flip_frac": 0.0})
            acc["n"] += 1
            for k in ("mean_abs_msg", "p90_abs_msg", "sat_frac", "flip_frac"):
                acc[k] += st[k]
        if not conv:
            nonconv += 1
            osc.append(stats[-1].get("oscillating_var_frac", 0.0))
            resid.append(stats[-1]["unsat_checks"])
            low_resid += int(stats[-1]["unsat_checks"] <= LOW_RESID)
    curve = [{"iter": it, **{k: v[k] / v["n"] for k in
                            ("mean_abs_msg", "p90_abs_msg", "sat_frac", "flip_frac")},
              "shots_still_running": v["n"]}
             for it, v in sorted(per_iter.items())]
    metrics = {
        "ms_scaling": alpha, "max_iter": max_iter, "system": name, "shots": shots,
        "sat_threshold_llr": ms.sat_thresh,
        "structure": tanner_structure(H),
        "per_iter": curve,
        "numpy_nonconverge_frac": nonconv / shots,
        "trapped": {"oscillating_var_frac_mean": float(np.mean(osc)) if osc else None,
                    "unsat_checks_mean": float(np.mean(resid)) if resid else None,
                    "low_residual_frac": low_resid / nonconv if nonconv else None},
        **library_rescue(H, priors, syn, checker, alpha, max_iter, osd_order),
    }
    return metrics, distance, p


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end check: small code, 40 shots, 20 iterations")
    ap.add_argument("--shots", type=int, default=400)
    ap.add_argument("--ms", type=float, nargs="+", default=MS)
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=DEFAULT_SYSTEMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=MAX_ITER, dest="max_iter")
    ap.add_argument("--osd-order", type=int, default=7, dest="osd_order")
    ap.add_argument("--validate-shots", type=int, default=200, dest="validate_shots")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.smoke:
        # --smoke only fills axes the caller did not pin, so "--smoke --systems bb144_codecap" holds
        for k, v in SMOKE.items():
            if "--" + k.replace("_", "-") not in sys.argv:
                setattr(args, k, v)
    return args


if __name__ == "__main__":
    args = parse_args()
    os.makedirs("results", exist_ok=True)
    print("validating the numpy min-sum loop against ldpc BpDecoder ([[72,12,6]] code-capacity)",
          flush=True)
    records = [make_record("minsum_validation", 6, "bp", P_CODECAP, 7,
                           {"checks": validate(args.validate_shots, args.max_iter)})]
    for name in args.systems:
        for alpha in args.ms:
            metrics, distance, p = probe(name, alpha, args.shots, args.seed, args.max_iter,
                                         args.osd_order)
            records.append(make_record(f"{name}_mechanism", distance, "bp+bposd_cs", p,
                                       args.seed, metrics))
            last = metrics["per_iter"][-1]
            print(f"  {name} ms={alpha}: BP nonconv {metrics['bp_nonconverge_frac']:.2f} "
                  f"OSD rescue {metrics['osd_rescue_frac']} | mean|msg| {last['mean_abs_msg']:.1f} "
                  f"sat {last['sat_frac']:.3f} | low-residual stuck "
                  f"{metrics['trapped']['low_residual_frac']}", flush=True)
            with open(args.out, "w") as f:
                json.dump(records, f, indent=1)
    print(f"DONE. {len(records)} records -> {args.out}", flush=True)
