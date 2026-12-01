import numpy as np
from dcb.gf2 import gf2_rref, gf2_rank, in_rowspace


def test_rank_of_identity_is_n():
    assert gf2_rank(np.eye(5, dtype=np.uint8)) == 5


def test_rank_drops_for_dependent_rows():
    M = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], np.uint8)  # row0 == row1
    assert gf2_rank(M) == 2


def test_rowspace_membership():
    basis = np.array([[1, 0, 1], [0, 1, 1]], np.uint8)
    piv = [0, 1]
    assert in_rowspace(np.array([1, 1, 0], np.uint8), basis, piv) is True   # row0 ^ row1
    assert in_rowspace(np.array([1, 0, 0], np.uint8), basis, piv) is False
