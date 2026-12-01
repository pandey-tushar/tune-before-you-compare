# run/

Scripts that produce the data in `results/`.

- `tune.py`, `run_tuning_evidence.py`: frozen held-out tuning on seed 99.
- `run_frontier.py`, `validate_cost.py`: surface-code and BB code-capacity runs, operation count against wall-clock time.
- `run_mssweep_multiseed.py`: code-capacity min-sum sweep on [[144,12,12]] over seeds 99, 100, 101.
- `run_circuit_mssweep.py`, `run_circuit_mssweep_bb144.py`: circuit-level min-sum sweeps on [[72,12,6]] and [[144,12,12]].
- `run_parallel_threshold.py`, `run_circuit_bb*.py`, `run_circuit_d18_probe.py`: circuit-level BB distance scaling.
- `run_bb_codecap_ext.py`: extended code-capacity sweep on BB codes.
- `ml_fairness_demo.py`, `ml_circuit_demo.py`, `ml_circuit_gru*.py`: learned-decoder comparisons.
- `sweep_hyperparams.py`, `mechanism_ms.py`, `tuning_sensitivity.py`, `flop_model.py`, `matched_accuracy.py`, `report.py`: supporting analyses.
