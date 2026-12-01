from dcb.analysis import aggregate, matched_accuracy_p, two_prop_z


def _rec(family, distance, decoder, p, ler, ops=100.0):
    return {"family": family, "distance": distance, "decoder": decoder, "p": p,
            "seed": 0, "metrics": {"ler": ler, "ops_per_shot": ops, "shots": 1000}}


def test_aggregate_means_across_seeds():
    recs = [_rec("bb", 6, "bp", 0.03, 0.10), _rec("bb", 6, "bp", 0.03, 0.20)]
    agg = aggregate(recs)
    a = agg[("bb", 6, "bp", 0.03)]
    assert a["n_seeds"] == 2
    assert abs(a["ler_mean"] - 0.15) < 1e-9
    assert a["total_shots"] == 2000


def test_matched_accuracy_interpolates_bracketed_target():
    recs = [_rec("bb", 6, "bp", 0.01, 0.01), _rec("bb", 6, "bp", 0.03, 0.10)]
    agg = aggregate(recs)
    p = matched_accuracy_p(agg, "bb", 6, "bp", target_ler=0.0316)  # ~geometric midpoint
    assert p is not None
    assert 0.01 < p < 0.03


def test_matched_accuracy_returns_none_when_unbracketed():
    recs = [_rec("bb", 6, "bp", 0.01, 0.05), _rec("bb", 6, "bp", 0.03, 0.10)]
    agg = aggregate(recs)
    assert matched_accuracy_p(agg, "bb", 6, "bp", target_ler=0.001) is None


def test_two_prop_z_zero_when_equal_and_positive_when_p1_higher():
    assert abs(two_prop_z(0.1, 1000, 0.1, 1000)) < 1e-9
    assert two_prop_z(0.12, 5000, 0.08, 5000) > 2.0   # clearly distinguishable
