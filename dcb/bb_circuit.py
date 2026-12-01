"""Circuit-level BB memory experiment.

Uses ldpc's published general-CSS syndrome-extraction construction
(ldpc.ckt_noise.css_code_memory_circuit, implementing Algorithm 1 of arXiv:2109.14609: measure X
then Z stabilizers each round, CNOTs scheduled by bipartite edge-coloring of the Tanner graph).

This is a grounded, library-provided circuit - NOT the bit-identical depth-7 schedule optimized in
Bravyi et al. 2024 (whose exact CNOT ordering is in figures we could not extract). The absolute
threshold may therefore differ from the paper's 0.8%; we report ours and use the paper value only as a
sanity-check order of magnitude. The decode-cost comparison (our subject) is valid for any correct
circuit-level DEM.
"""
from scipy.sparse import csr_matrix
from ldpc.ckt_noise.css_code_memory_circuit import make_css_code_memory_circuit

from dcb.codes import css_logicals


def build_bb_memory_circuit(Hx, Hz, rounds, p, basis="Z"):
    """A circuit-level depolarizing memory experiment for the CSS code (Hx, Hz)."""
    lx, lz = css_logicals(Hx, Hz)
    return make_css_code_memory_circuit(
        x_stabilizers=csr_matrix(Hx), z_stabilizers=csr_matrix(Hz),
        x_logicals=csr_matrix(lx), z_logicals=csr_matrix(lz),
        num_rounds=rounds, basis=basis,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)
