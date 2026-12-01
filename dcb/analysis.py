"""Aggregate frontier records across seeds and compute matched-accuracy cost."""
import json
from collections import defaultdict

import numpy as np

METRICS = ("ler", "ops_per_shot", "nonconverge_frac", "us_per_shot")


def binom_se(ler, shots):
    """Binomial standard error of a logical error rate estimated from `shots` shots."""
    return (ler * (1.0 - ler) / shots) ** 0.5


def two_prop_z(p1, n1, p2, n2):
    """Pooled two-proportion z-test statistic for H0: p1 == p2 (textbook convention)."""
    pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = (pool * (1.0 - pool) * (1.0 / n1 + 1.0 / n2)) ** 0.5
    return (p1 - p2) / se if se > 0 else float("nan")


def load(path):
    with open(path) as f:
        return json.load(f)


def aggregate(records):
    """Group records by (family, distance, decoder, p); return mean/std across seeds.

    Returns {(family, distance, decoder, p): {n_seeds, <metric>_mean, <metric>_std, ...}}.
    """
    groups = defaultdict(list)
    for r in records:
        key = (r["family"], r["distance"], r["decoder"], r["p"])
        groups[key].append(r["metrics"])
    agg = {}
    for key, ms in groups.items():
        a = {"n_seeds": len(ms), "total_shots": int(sum(m.get("shots", 0) for m in ms))}
        for metric in METRICS:
            vals = [m[metric] for m in ms if metric in m]
            if vals:
                a[f"{metric}_mean"] = float(np.mean(vals))
                a[f"{metric}_std"] = float(np.std(vals))
        agg[key] = a
    return agg


def matched_accuracy_p(agg, family, distance, decoder, target_ler):
    """Physical error rate p at which this config reaches target_ler (log-linear interp in p).

    Returns the interpolated p, or None if target_ler is not bracketed by the swept points.
    Lower required-p = the decoder needs better hardware to hit the target = effectively costlier.
    """
    pts = sorted(
        (p, a["ler_mean"])
        for (f, d, k, p), a in agg.items()
        if f == family and d == distance and k == decoder and "ler_mean" in a
    )
    for (p0, l0), (p1, l1) in zip(pts, pts[1:]):
        lo, hi = sorted((l0, l1))
        if lo <= target_ler <= hi and l0 != l1:
            # interpolate p linearly in log(LER)
            t = (np.log(target_ler) - np.log(l0)) / (np.log(l1) - np.log(l0))
            return float(p0 + t * (p1 - p0))
    return None
