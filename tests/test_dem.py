import numpy as np
import stim
from dcb.dem import dem_to_matrices


def _surface_d3(decompose):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.006,
        before_measure_flip_probability=0.006,
        after_reset_flip_probability=0.006)
    return c.detector_error_model(decompose_errors=decompose)


def test_dem_shapes_and_priors_on_surface_d3():
    dem = _surface_d3(decompose=False)
    H, L, pr = dem_to_matrices(dem)
    assert H.shape[0] == dem.num_detectors
    assert L.shape[0] == dem.num_observables
    assert H.shape[1] == L.shape[1] == pr.shape[0]   # one column per error mechanism
    assert ((pr > 0) & (pr < 1)).all()               # valid probabilities
    assert set(np.unique(H)).issubset({0, 1})        # binary parity-check


def test_undecomposed_dem_has_no_duplicate_columns():
    # Guards review-finding C3: BP+OSD must decode the hyperedge model, where every error
    # mechanism is a distinct column. (The decomposed DEM collapses to duplicate columns.)
    dem = _surface_d3(decompose=False)
    H, _, _ = dem_to_matrices(dem)
    cols = {tuple(H[:, j]) for j in range(H.shape[1])}
    assert len(cols) == H.shape[1]                   # all columns unique
