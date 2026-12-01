from dcb.cost import implied_ns_per_op, op_count


def test_op_count_is_iter_times_nnz():
    assert op_count(9, 216) == 1944


def test_op_count_zero_when_bp_converges_immediately():
    assert op_count(0, 216) == 0


def test_implied_ns_per_op_inverts_cleanly():
    # 50 us/shot over 2000 ops -> 25 ns/op
    assert abs(implied_ns_per_op(50.0, 2000.0) - 25.0) < 1e-9


def test_implied_ns_per_op_nan_on_zero_ops():
    import math
    assert math.isnan(implied_ns_per_op(50.0, 0.0))
