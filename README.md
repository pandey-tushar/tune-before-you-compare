# Tune before you compare

Code and data for "Tune before you compare: fair and cost-aware benchmarking of quantum error-correction decoders" by Tushar Pandey.

The paper shows that the min-sum scaling factor of belief propagation decides decoder comparisons on the rotated surface code and on the [[72,12,6]], [[144,12,12]] and [[288,12,18]] bivariate-bicycle codes, and that its optimum reverses between code-capacity and circuit-level noise.

## Layout

- `dcb/`: library code (codes, detector error models, decoders, cost count, tuning, statistics, provenance).
- `run/`: scripts that produce `results/` (see `run/README.md`).
- `results/`: raw results as JSON. Every record carries the seed, the library versions and the git hash of the development repository it was produced in.
- `tuning_config.json`, `tuning_config_circuit.json`: the frozen hyperparameters.
- `paper/make_figs.py`, `paper/figs/`: the figures in the paper.
- `tests/`: unit tests.

## Use

```
pip install -r requirements.txt
pytest tests
python paper/make_figs.py . paper/figs
```

Seeds 0, 1 and 2 are reported, seed 99 is held out for tuning, and circuit-level scaling seeds start at 1000.
