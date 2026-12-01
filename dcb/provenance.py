"""Stamp benchmark results with reproducibility provenance."""
import subprocess

import ldpc
import numpy
import pymatching
import scipy
import stim


def _git_hash():
    """Short HEAD hash, suffixed '-dirty' if the *code* (dcb/ run/ tests/) has uncommitted changes.

    Scoped to code on purpose: a run writes tracked output files (results/, run logs) as it executes,
    which would otherwise always flag dirty. We care whether the code that produced the data was clean.
    """
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "dcb", "run", "tests"], text=True).strip()
        return f"{h}-dirty" if dirty else h
    except Exception:
        return "nogit"


def _versions():
    return {
        "stim": stim.__version__,
        "pymatching": pymatching.__version__,
        "ldpc": ldpc.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }


def make_record(family, distance, decoder, p, seed, metrics):
    return {
        "family": family,
        "distance": distance,
        "decoder": decoder,
        "p": p,
        "seed": seed,
        "metrics": metrics,
        "versions": _versions(),
        "git_hash": _git_hash(),
    }
