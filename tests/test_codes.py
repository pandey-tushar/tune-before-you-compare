import numpy as np
from dcb.codes import (build_bb_72_12_6, build_bb_144_12_12, build_bb_288_12_18,
                       css_logicals)
from dcb.gf2 import gf2_rank


def test_css_logicals_on_bb72():
    Hx, Hz = build_bb_72_12_6()
    lx, lz = css_logicals(Hx, Hz)
    assert lx.shape == (12, 72) and lz.shape == (12, 72)   # k=12 logicals each
    assert (lx @ Hz.T % 2 == 0).all()                      # X-logicals commute with Z-checks
    assert (lz @ Hx.T % 2 == 0).all()                      # Z-logicals commute with X-checks
    assert gf2_rank((lx @ lz.T) % 2) == 12                 # full symplectic pairing


def test_bb_72_dimensions_and_commutation():
    Hx, Hz = build_bb_72_12_6()
    assert Hx.shape[1] == 72                      # n qubits
    assert (Hx @ Hz.T % 2 == 0).all()             # CSS commutation
    assert int(Hx.sum(0).max()) == 3              # non-graphlike column weight


def test_bb_72_has_twelve_logical_qubits():
    Hx, Hz = build_bb_72_12_6()
    k = 72 - gf2_rank(Hx) - gf2_rank(Hz)
    assert k == 12


def test_bb_144_gross_code_dimensions_and_k():
    Hx, Hz = build_bb_144_12_12()
    assert Hx.shape[1] == 144                     # n qubits
    assert (Hx @ Hz.T % 2 == 0).all()             # CSS commutation
    assert int(Hx.sum(0).max()) == 3              # non-graphlike column weight
    k = 144 - gf2_rank(Hx) - gf2_rank(Hz)
    assert k == 12                                # gross code also encodes 12 logicals


def test_bb_288_dimensions_and_k():
    Hx, Hz = build_bb_288_12_18()
    assert Hx.shape[1] == 288                      # n qubits
    assert (Hx @ Hz.T % 2 == 0).all()             # CSS commutation (custom polynomials)
    assert int(Hx.sum(0).max()) == 3              # non-graphlike column weight
    k = 288 - gf2_rank(Hx) - gf2_rank(Hz)
    assert k == 12                                # completes the k=12, d=6/12/18 family
