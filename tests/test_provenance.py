import json
from dcb.provenance import make_record


def test_record_contains_required_provenance():
    rec = make_record(
        family="surface", distance=3, decoder="MWPM", p=0.006, seed=0,
        metrics={"ler": 0.0158, "us_per_shot": 0.30})
    for key in ("family", "distance", "decoder", "p", "seed", "metrics",
                "versions", "git_hash"):
        assert key in rec
    assert rec["versions"]["stim"]                 # version captured, non-empty
    assert json.dumps(rec)                         # JSON-serializable
