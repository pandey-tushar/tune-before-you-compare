"""Uniform universal-decoder adapters with machine-independent op-count instrumentation.

The op-count metric is BP message-updates per shot = dec.iter * nnz(H), read directly off the
ldpc decoder (finding 0.3). It does not depend on this machine's clock speed, so it is the
reproducible cost backbone the paper rests on (finding 0.6: prior work reports wall-clock only).
"""
from ldpc import BpDecoder, BpLsdDecoder, BpOsdDecoder
from scipy.sparse import csr_matrix

# The universal-decoder frontier (all run on any code, graphlike or not). MWPM is handled
# separately because it is graphlike-only and exposes no iteration count.
UNIVERSAL_KINDS = ("bp", "bposd0", "bposd_cs", "bplsd")


def make_decoder(kind, H, channel_probs, max_iter=40, bp_method="ms", osd_order=7,
                 ms_scaling_factor=1.0, schedule="parallel"):
    """Build a configured ldpc decoder for one of UNIVERSAL_KINDS.

    `schedule` is the BP message schedule ("parallel" = flooding, "serial" = layered); "parallel"
    is the ldpc default, so leaving it unset reproduces every pre-existing run.
    """
    Hs = csr_matrix(H)
    cp = list(channel_probs)
    common = dict(channel_probs=cp, max_iter=max_iter, bp_method=bp_method,
                  ms_scaling_factor=ms_scaling_factor, schedule=schedule)
    if kind == "bp":
        return BpDecoder(Hs, **common)
    if kind == "bposd0":
        return BpOsdDecoder(Hs, osd_method="osd_e", osd_order=0, **common)
    if kind == "bposd_cs":
        return BpOsdDecoder(Hs, osd_method="osd_cs", osd_order=osd_order, **common)
    if kind == "bplsd":
        return BpLsdDecoder(Hs, lsd_order=0, **common)
    raise ValueError(f"unknown decoder kind: {kind}")


def bp_message_updates(dec, nnz):
    """Machine-independent op-count for this shot: BP iterations x nonzeros in H."""
    return dec.iter * nnz
