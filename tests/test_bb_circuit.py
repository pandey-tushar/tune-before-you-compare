from dcb.bb_circuit import build_bb_memory_circuit
from dcb.codes import build_bb_72_12_6


def test_noiseless_detectors_are_deterministic():
    Hx, Hz = build_bb_72_12_6()
    c = build_bb_memory_circuit(Hx, Hz, rounds=6, p=0.0)
    det = c.compile_detector_sampler().sample(shots=64)
    assert not det.any()             # a valid circuit: zero noise => all detectors fire 0


def test_dem_has_expected_detector_and_observable_counts():
    Hx, Hz = build_bb_72_12_6()
    c = build_bb_memory_circuit(Hx, Hz, rounds=6, p=0.003)
    dem = c.detector_error_model(decompose_errors=False)
    assert dem.num_detectors == 72 * 6        # 72 checks (36 X + 36 Z) × 6 rounds
    assert dem.num_observables == 12          # k=12 logicals
    assert dem.num_errors > 0
