"""Parse a stim detector-error-model into (H, logicals, priors)."""
import numpy as np


def dem_to_matrices(dem):
    D, O = dem.num_detectors, dem.num_observables
    Hs, Ls, pr = [], [], []
    for inst in dem.flattened():
        if inst.type == "error":
            ds, ls = [], []
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    ds.append(t.val)
                elif t.is_logical_observable_id():
                    ls.append(t.val)
            Hs.append(ds)
            Ls.append(ls)
            pr.append(inst.args_copy()[0])
    E = len(pr)
    H = np.zeros((D, E), np.uint8)
    L = np.zeros((O, E), np.uint8)
    for j, (ds, ls) in enumerate(zip(Hs, Ls)):
        for d_ in ds:
            H[d_, j] = 1
        for l in ls:
            L[l, j] = 1
    return H, L, np.array(pr, float)
