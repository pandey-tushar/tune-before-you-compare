"""GF(2) linear algebra: reduced row echelon, rank, rowspace membership."""
import numpy as np


def gf2_rref(Min):
    Mx = Min.copy().astype(np.uint8)
    rows, cols = Mx.shape
    piv, r = [], 0
    for c in range(cols):
        sel = -1
        for i in range(r, rows):
            if Mx[i, c]:
                sel = i
                break
        if sel < 0:
            continue
        Mx[[r, sel]] = Mx[[sel, r]]
        for i in range(rows):
            if i != r and Mx[i, c]:
                Mx[i] ^= Mx[r]
        piv.append(c)
        r += 1
        if r == rows:
            break
    return Mx[:r], piv


def gf2_rank(M):
    return len(gf2_rref(M)[0])


def in_rowspace(v, basis, piv):
    v = v.copy().astype(np.uint8)
    for row, pc in zip(basis, piv):
        if v[pc]:
            v ^= row
    return not bool(v.any())
