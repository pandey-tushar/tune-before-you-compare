from dcb.tuning import select_config


def _r(osd, mi, ms, ler, shots=4000):
    return {"config": {"osd_order": osd, "max_iter": mi, "ms_scaling_factor": ms},
            "ler": ler, "shots": shots}


def test_picks_lowest_ler_when_clearly_separated():
    res = [_r(0, 30, 1.0, 0.20), _r(20, 100, 0.625, 0.05)]
    assert select_config(res)["osd_order"] == 20


def test_breaks_statistical_tie_toward_cheaper():
    # 0.050 vs 0.051 at 4000 shots: within 1 SE (~0.0035) -> pick the cheaper (osd_order 10).
    res = [_r(20, 100, 1.0, 0.050), _r(10, 60, 1.0, 0.051)]
    chosen = select_config(res)
    assert chosen["osd_order"] == 10 and chosen["max_iter"] == 60


def test_does_not_downgrade_when_difference_is_significant():
    # 0.05 vs 0.09 at 4000 shots is far beyond 1 SE -> keep the better (osd_order 20).
    res = [_r(20, 100, 1.0, 0.05), _r(10, 60, 1.0, 0.09)]
    assert select_config(res)["osd_order"] == 20
