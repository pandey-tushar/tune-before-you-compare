"""Machine-independent operation-count cost model, and helpers to validate it against wall-clock.

The metric is a SINGLE term, independent of this machine's clock speed:

    op_count = iter * nnz(H)        BP message-updates per shot (dec.iter measured; finding 0.3)

We tested adding an analytic OSD-0 Gaussian-elimination term (~ (2/3) rank^3). The wall-clock
validation REFUTED it: empirically OSD-0 adds < ~30% over plain BP, whereas the rank^3 term predicts
OSD-0 dominating by ~40x. So we do not include it - the faithful machine-independent cost is the BP
message-update count alone. (See run/validate_cost.py: per-op wall-clock is stable across a 130x
op-count range on the surface family.)

The ONE decoder whose cost this does not capture is BP+OSD-cs, whose combination sweep adds an
implementation-specific premium that grows with code size. We report that premium as a *measured*
overhead (implied_ns_per_op), never folded into the machine-independent count.
"""


def op_count(bp_iter, nnz):
    """Machine-independent op-count for one shot: BP iterations x nonzeros in H."""
    return bp_iter * nnz


def implied_ns_per_op(us_per_shot, ops):
    """Wall-clock nanoseconds per op. Stable across decoders/codes => op-count is a faithful proxy;
    a large value flags un-modeled work (the BP+OSD-cs combination-sweep premium)."""
    if ops <= 0:
        return float("nan")
    return us_per_shot * 1000.0 / ops
