from dcb.parallel import aggregate_chunks, make_tasks, worker

TUNE = {"osd_order": 7, "max_iter": 60, "ms_scaling_factor": 0.625}


def test_make_tasks_splits_shots_with_distinct_seeds():
    tasks = make_tasks("bb72", 6, 0.002, total_shots=1000, chunk_shots=300, kind="bposd0", tune=TUNE)
    assert sum(t["shots"] for t in tasks) == 1000           # all shots accounted for
    assert [t["seed"] for t in tasks] == [0, 1, 2, 3]       # 300+300+300+100, distinct seeds
    assert all(t["key"] == ("bb72", 6, "bposd0", 0.002) for t in tasks)


def _threshold_tasks(monkeypatch, tune_env):
    import json
    from run.run_parallel_threshold import select_run
    if tune_env is None:
        monkeypatch.delenv("TUNE", raising=False)
    else:
        monkeypatch.setenv("TUNE", tune_env)
    config_path, out_path, seed0 = select_run()
    with open(config_path) as f:
        c = json.load(f)["bb144"]
    tune = {k: c[k] for k in ("osd_order", "max_iter", "ms_scaling_factor")}
    return out_path, make_tasks("bb144", 12, 0.002, 1000, 500, "bposd0", tune, seed0=seed0)


def test_threshold_runner_circuit_tune_selects_ms1_and_seed1000(monkeypatch):
    out_path, tasks = _threshold_tasks(monkeypatch, "circuit")
    assert out_path == "results/threshold_parallel_ms1.json"
    assert all(t["ms"] == 1.0 for t in tasks)
    assert [t["seed"] for t in tasks] == [1000, 1001]


def test_threshold_runner_default_unchanged(monkeypatch):
    out_path, tasks = _threshold_tasks(monkeypatch, None)
    assert out_path == "results/threshold_parallel.json"
    assert all(t["ms"] == 0.625 for t in tasks)
    assert [t["seed"] for t in tasks] == [0, 1]


def test_aggregate_chunks_sums_to_pooled_rates():
    chunks = [{"key": "k", "shots": 100, "fails": 3, "ops": 1000, "nonconv": 50},
              {"key": "k", "shots": 100, "fails": 5, "ops": 1400, "nonconv": 60}]
    out = aggregate_chunks(chunks)["k"]
    assert out["shots"] == 200
    assert out["ler"] == 8 / 200                            # pooled failure rate
    assert out["ops_per_shot"] == 2400 / 200
    assert out["nonconverge_frac"] == 110 / 200


def test_worker_runs_one_small_chunk():
    # a single worker call (no Pool) on a tiny d=6 chunk produces sane counts.
    t = make_tasks("bb72", 6, 0.002, total_shots=20, chunk_shots=20, kind="bposd0", tune=TUNE)[0]
    r = worker(t)
    assert r["shots"] == 20 and 0 <= r["fails"] <= 20 and r["ops"] > 0
