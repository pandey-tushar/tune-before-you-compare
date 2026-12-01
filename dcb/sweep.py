"""Decoder-frontier sweeps with machine-independent op-count.

Two noise substrates, both lifted from the verified toy experiments:
  * code-capacity on a parity-check matrix (BB QLDPC; failure = residual not a stabilizer), and
  * circuit-level via a stim detector-error-model (surface; failure = predicted observable wrong).
"""
import time

import numpy as np
import pymatching
import stim
from scipy.sparse import csr_matrix

from dcb.decoders import UNIVERSAL_KINDS, bp_message_updates, make_decoder
from dcb.dem import dem_to_matrices
from dcb.gf2 import gf2_rref, in_rowspace


def sweep_code_capacity(Hx, Hz, p, shots, seed, kinds=UNIVERSAL_KINDS, max_iter=40,
                        osd_order=7, ms_scaling_factor=1.0, schedule="parallel"):
    """Code-capacity bit-flip at rate p on Hx. failure = residual e^ehat not in rowspace(Hz).

    Returns {kind: {ler, ops_per_shot, nonconverge_frac, us_per_shot, shots}}.
    """
    rng = np.random.default_rng(seed)
    n = Hx.shape[1]
    nnz = int(Hx.sum())
    Hz_basis, Hz_piv = gf2_rref(Hz)
    E = (rng.random((shots, n)) < p).astype(np.uint8)
    S = (E @ Hx.T % 2).astype(np.uint8)
    out = {}
    for kind in kinds:
        dec = make_decoder(kind, Hx, [p] * n, max_iter=max_iter, osd_order=osd_order,
                           ms_scaling_factor=ms_scaling_factor, schedule=schedule)
        fails = ops = osd_trig = 0
        t0 = time.perf_counter()
        for i in range(shots):
            eh = dec.decode(S[i]).astype(np.uint8)
            ops += bp_message_updates(dec, nnz)
            if not dec.converge:
                osd_trig += 1
            if not in_rowspace(E[i] ^ eh, Hz_basis, Hz_piv):
                fails += 1
        dt = time.perf_counter() - t0
        out[kind] = dict(ler=fails / shots, ops_per_shot=ops / shots,
                         nonconverge_frac=osd_trig / shots, us_per_shot=dt / shots * 1e6, shots=shots)
    return out


def sweep_circuit_universal(circuit, shots, seed, kinds=UNIVERSAL_KINDS, max_iter=60,
                            osd_order=7, ms_scaling_factor=0.625, schedule="parallel"):
    """Universal-decoder frontier on any stim circuit's DEM (k observables; e.g. circuit-level BB).

    failure = ANY of the k logical observables predicted wrong. Undecomposed DEM (non-graphlike).
    """
    dem = circuit.detector_error_model(decompose_errors=False)
    H, L, pr = dem_to_matrices(dem)
    nnz = int(H.sum())
    samp = circuit.compile_detector_sampler(seed=seed)
    syn, obs = samp.sample(shots=shots, separate_observables=True)
    syn = syn.astype(np.uint8)
    out = {}
    for kind in kinds:
        dec = make_decoder(kind, H, list(pr), max_iter=max_iter, osd_order=osd_order,
                           ms_scaling_factor=ms_scaling_factor, schedule=schedule)
        fails = ops = nonconv = 0
        t0 = time.perf_counter()
        for i in range(shots):
            eh = dec.decode(syn[i]).astype(np.uint8)
            ops += bp_message_updates(dec, nnz)
            if not dec.converge:
                nonconv += 1
            if ((L @ eh) % 2 != obs[i]).any():
                fails += 1
        dt = time.perf_counter() - t0
        out[kind] = dict(ler=fails / shots, ops_per_shot=ops / shots,
                         nonconverge_frac=nonconv / shots, us_per_shot=dt / shots * 1e6, shots=shots)
    return out


def _surface_dem(d, p, decompose):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p)
    return c, c.detector_error_model(decompose_errors=decompose)


def sweep_surface_mwpm(d, p, shots, seed):
    """MWPM baseline on the surface code circuit-level DEM (decomposed, graphlike)."""
    c, dem = _surface_dem(d, p, decompose=True)
    samp = c.compile_detector_sampler(seed=seed)
    syn, obs = samp.sample(shots=shots, separate_observables=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    t0 = time.perf_counter()
    pred = m.decode_batch(syn)
    dt = time.perf_counter() - t0
    ler = float((pred[:, 0] != obs[:, 0]).mean())
    return dict(ler=ler, us_per_shot=dt / shots * 1e6, shots=shots)


def sweep_surface_universal(d, p, shots, seed, kinds=UNIVERSAL_KINDS, max_iter=30,
                            osd_order=7, ms_scaling_factor=1.0, schedule="parallel"):
    """Universal-decoder frontier on the surface DEM. failure = predicted observable wrong.

    Uses the UNDECOMPOSED (hyperedge) error model: BP+OSD handles hyperedges natively, and
    decomposing would feed it duplicate/collapsed columns (review finding C3). MWPM, which needs
    a graphlike model, uses the decomposed DEM in sweep_surface_mwpm instead.
    """
    c, dem = _surface_dem(d, p, decompose=False)
    H, L, pr = dem_to_matrices(dem)
    nnz = int(H.sum())
    samp = c.compile_detector_sampler(seed=seed)
    syn, obs = samp.sample(shots=shots, separate_observables=True)
    syn = syn.astype(np.uint8)
    out = {}
    for kind in kinds:
        dec = make_decoder(kind, H, list(pr), max_iter=max_iter, osd_order=osd_order,
                           ms_scaling_factor=ms_scaling_factor, schedule=schedule)
        fails = ops = osd_trig = 0
        t0 = time.perf_counter()
        for i in range(shots):
            eh = dec.decode(syn[i]).astype(np.uint8)
            ops += bp_message_updates(dec, nnz)
            if not dec.converge:
                osd_trig += 1
            if int((L @ eh % 2)[0]) != obs[i, 0]:
                fails += 1
        dt = time.perf_counter() - t0
        out[kind] = dict(ler=fails / shots, ops_per_shot=ops / shots,
                         nonconverge_frac=osd_trig / shots, us_per_shot=dt / shots * 1e6, shots=shots)
    return out
