"""Analytic FLOP cost model and power-law scaling fit.

The op-count (iter × nnz(H)) counts BP message-updates. Each min-sum update is a small fixed number of
floating-point ops - a check-node min/sign over its neighbours and a bit-node sum - so
FLOPs/shot = op_count × FLOPS_PER_EDGE with FLOPS_PER_EDGE an O(1) constant. The analytic value is
*extrapolation*: op-count scales as a power of the code distance (fit from the measured points), letting us
predict cost at distances too large to run. FLOPS_PER_EDGE is a transparent stated constant - the FLOP
count is the op-count rescaled, so it inherits the op-count's machine-independence and its BP-stage scope.
"""
import numpy as np

# ~min-sum check-node update (min + sign over the edge) + bit-node update (sum), per edge per iteration.
FLOPS_PER_EDGE = 6.0


def bp_flops_per_shot(op_count):
    """FLOP estimate per shot for the BP stage."""
    return op_count * FLOPS_PER_EDGE


def fit_power_law(xs, ys):
    """Fit y = a | x^alpha by least squares in log-log space. Returns (alpha, a)."""
    lx, ly = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    alpha, log_a = np.polyfit(lx, ly, 1)
    return float(alpha), float(np.exp(log_a))


def predict(x, alpha, a):
    """Power-law prediction a | x^alpha (for extrapolating op-count/FLOPs to unrun distances)."""
    return a * np.asarray(x, float) ** alpha
