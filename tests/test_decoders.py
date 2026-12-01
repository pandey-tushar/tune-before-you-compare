import numpy as np
from dcb.decoders import make_decoder, bp_message_updates, UNIVERSAL_KINDS


H = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
CP = [0.1] * H.shape[1]


def test_every_universal_kind_builds_and_decodes():
    synd = np.array([1, 0, 1], np.uint8)
    for kind in UNIVERSAL_KINDS:
        dec = make_decoder(kind, H, CP)
        corr = dec.decode(synd)
        assert corr.shape[0] == H.shape[1]            # correction over data bits
        assert hasattr(dec, "iter") and hasattr(dec, "converge")


def test_bp_message_updates_is_iter_times_nnz():
    dec = make_decoder("bposd_cs", H, CP)
    dec.decode(np.array([1, 1, 1], np.uint8))
    nnz = int(H.sum())
    assert bp_message_updates(dec, nnz) == dec.iter * nnz
