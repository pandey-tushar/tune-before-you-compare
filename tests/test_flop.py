import numpy as np
from dcb.flop import bp_flops_per_shot, fit_power_law, predict


def test_bp_flops_scales_op_count():
    assert bp_flops_per_shot(1000) == 6000.0


def test_fit_power_law_recovers_known_exponent():
    xs = [3, 5, 7, 9]
    ys = [2.0 * x ** 3 for x in xs]            # y = 2 x^3
    alpha, a = fit_power_law(xs, ys)
    assert abs(alpha - 3.0) < 1e-6
    assert abs(a - 2.0) < 1e-6


def test_predict_matches_fit():
    alpha, a = 5.3, 1.5
    assert abs(predict(9, alpha, a) - a * 9 ** alpha) < 1e-6
    assert np.allclose(predict([3, 5], alpha, a), [a * 3 ** alpha, a * 5 ** alpha])
