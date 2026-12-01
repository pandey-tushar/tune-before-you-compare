"""Frozen-tuning selection rule (spec §5).

Given grid-search results on HELD-OUT data, pick the lowest-LER config - but among configs whose LER
is statistically tied with the best (within 1 binomial SE), pick the CHEAPEST. This prevents
over-tuning to an expensive config (e.g. osd_order=20) when a cheaper one is just as good, which would
otherwise inflate the very decode-cost the benchmark measures.
"""
from dcb.analysis import binom_se

# Cost ordering of a config: lower osd_order then lower max_iter is cheaper. ms_scaling is cost-neutral,
# but is included last as a deterministic tiebreak so selection never depends on input order.
def _cost_key(cfg):
    return (cfg["osd_order"], cfg["max_iter"], cfg["ms_scaling_factor"])


def select_config(results):
    """results: list of {"config": {osd_order,max_iter,ms_scaling_factor}, "ler": float, "shots": int}.

    Returns the chosen config dict.
    """
    best = min(results, key=lambda r: r["ler"])
    tol = binom_se(best["ler"], best["shots"])
    tied = [r for r in results if r["ler"] <= best["ler"] + tol]
    return min(tied, key=lambda r: _cost_key(r["config"]))["config"]
