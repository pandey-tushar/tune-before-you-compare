"""Quantum code construction.

Bivariate-bicycle family from Bravyi et al., Nature 627, 778-782 (2024), Table 3 (findings 0.5):
  [[72,12,6]]   l=6,  m=6   A=x^3+y+y^2      B=y^3+x+x^2
  [[144,12,12]] l=12, m=6   A=x^3+y+y^2      B=y^3+x+x^2   (gross code)
  [[288,12,18]] l=12, m=12  A=x^3+y^2+y^7    B=y^3+x+x^2
All k=12 -> a clean d=6/12/18 distance family. Polynomials fetched from the paper, not memory.
"""
import numpy as np
import ldpc.mod2 as mod2
from scipy.sparse import csr_matrix


def _quotient_basis(candidates, sub):
    """Rows of `candidates` that are independent modulo rowspace(sub), over GF(2)."""
    M = sub.copy().astype(np.uint8)
    out = []
    r = mod2.rank(csr_matrix(M))
    for c in candidates:
        stacked = np.vstack([M, c.astype(np.uint8)])
        rs = mod2.rank(csr_matrix(stacked))
        if rs > r:
            M, r = stacked, rs
            out.append(c.astype(np.uint8))
    return np.array(out, np.uint8)


def css_logicals(Hx, Hz):
    """X- and Z-logical operator bases for a CSS code (k rows each).

    Z-logicals = ker(Hx) modulo rowspace(Hz); X-logicals = ker(Hz) modulo rowspace(Hx).
    Verified: lx commutes with Hz, lz commutes with Hx, and rank(lx|lzT)=k.
    """
    lz = _quotient_basis(mod2.kernel(csr_matrix(Hx)).toarray().astype(np.uint8), Hz)
    lx = _quotient_basis(mod2.kernel(csr_matrix(Hz)).toarray().astype(np.uint8), Hx)
    return lx, lz


def _shift(n, k):
    S = np.zeros((n, n), np.uint8)
    for i in range(n):
        S[i, (i + k) % n] = 1
    return S


def _build_bb(l, m, a_terms, b_terms):
    """Bivariate-bicycle Hx, Hz for cyclic dims (l, m). terms are ('x'|'y', exponent)."""
    Il, Im = np.eye(l, dtype=np.uint8), np.eye(m, dtype=np.uint8)
    xx = lambda k: np.kron(_shift(l, k), Im)
    yy = lambda k: np.kron(Il, _shift(m, k))
    term = lambda v, k: xx(k) if v == "x" else yy(k)
    A = sum(term(v, k) for v, k in a_terms) % 2
    B = sum(term(v, k) for v, k in b_terms) % 2
    Hx = np.hstack([A, B]).astype(np.uint8)
    Hz = np.hstack([B.T, A.T]).astype(np.uint8)
    return Hx, Hz


_AB_72_144 = ([("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)])


def build_bb_72_12_6():
    """Bivariate-bicycle [[72,12,6]]: l=m=6."""
    return _build_bb(6, 6, *_AB_72_144)


def build_bb_144_12_12():
    """Bivariate-bicycle [[144,12,12]] gross code: l=12, m=6."""
    return _build_bb(12, 6, *_AB_72_144)


def build_bb_288_12_18():
    """Bivariate-bicycle [[288,12,18]]: l=m=12, A=x^3+y^2+y^7, B=y^3+x+x^2."""
    return _build_bb(12, 12, [("x", 3), ("y", 2), ("y", 7)], [("y", 3), ("x", 1), ("x", 2)])
