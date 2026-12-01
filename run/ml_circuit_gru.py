# Circuit-level learned decoder, take 2: a recurrent (GRU) decoder over the 6 syndrome rounds of
# [[72,12,6]] (the feedforward MLP failed because it ignored the round structure). Detectors are 6 rounds x
# 72 checks; we feed them as a length-6 sequence to a bidirectional GRU and predict the 12 logical
# observables. Compared on identical test shots to BP-OSD at the in-regime tuning (ms=1.0, optimal at
# circuit level) and the transferred code-capacity value (ms=0.625). Same metric: all 12 observables right.
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from dcb.codes import build_bb_72_12_6
from dcb.bb_circuit import build_bb_memory_circuit
from dcb.dem import dem_to_matrices
from dcb.decoders import make_decoder
from dcb.provenance import make_record

torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
Hx, Hz = build_bb_72_12_6()
ROUNDS, CHECKS = 6, 72


class GRUDec(nn.Module):
    def __init__(self, checks, k, hidden=192, layers=2):
        super().__init__()
        self.gru = nn.GRU(checks, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=0.1 if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 256), nn.ReLU(), nn.Linear(256, k))

    def forward(self, x):                      # x: (B, ROUNDS, CHECKS)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])        # last step of the bi-GRU


def to_seq(syn, perm):
    return syn[:, perm].reshape(-1, ROUNDS, CHECKS).astype(np.float32)


def train(model, syn, obs, steps=10000, batch=4096):
    rng = np.random.default_rng(1)
    opt = torch.optim.Adam(model.parameters(), lr=1.2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(syn)
    model.train()
    for step in range(steps):
        idx = rng.integers(0, n, batch)
        x = torch.from_numpy(syn[idx])
        y = torch.from_numpy(obs[idx].astype(np.float32))
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            print(f"    [step {step}] loss {loss.item():.4f}", flush=True)
    return model


def gru_ler(model, syn, obs):
    model.eval()
    with torch.no_grad():
        pred = (model(torch.from_numpy(syn)) > 0).numpy().astype(np.uint8)
    return float((pred != obs.astype(np.uint8)).any(axis=1).mean())


def bposd_ler(H, L, pr, syn, obs, ms):
    dec = make_decoder("bposd0", H, list(pr), max_iter=60, osd_order=0, ms_scaling_factor=ms)
    fails = sum(((L @ dec.decode(syn[i])) % 2 != obs[i]).any() for i in range(len(syn)))
    return fails / len(syn)


print("Circuit-level GRU decoder vs BP-OSD on [[72,12,6]] (6 rounds)")
print(f"{'p':>6} {'GRU':>9} {'BP-OSD in-regime(1.0)':>22} {'BP-OSD transferred(0.625)':>26}")
records, TRAIN, TEST = [], 300000, 4000
for P in (0.003, 0.002):
    circ = build_bb_memory_circuit(Hx, Hz, rounds=ROUNDS, p=P)
    H, L, pr = dem_to_matrices(circ.detector_error_model(decompose_errors=False))
    # order detectors into (round, spatial) so each GRU timestep is one round's 72 checks, consistently
    coords = circ.get_detector_coordinates()
    perm = np.array(sorted(coords, key=lambda i: (coords[i][-1], coords[i][0])))
    rounds_of = [int(coords[i][-1]) for i in perm]
    assert len(perm) == ROUNDS * CHECKS and rounds_of == sorted(rounds_of), "unexpected detector layout"
    tr_syn, tr_obs = circ.compile_detector_sampler(seed=1).sample(shots=TRAIN, separate_observables=True)
    model = GRUDec(CHECKS, L.shape[0])
    train(model, to_seq(tr_syn.astype(np.uint8), perm), tr_obs.astype(np.uint8))
    te_syn, te_obs = circ.compile_detector_sampler(seed=99).sample(shots=TEST, separate_observables=True)
    te_u = te_syn.astype(np.uint8)
    t0 = time.perf_counter()
    g = gru_ler(model, to_seq(te_u, perm), te_obs)
    inr = bposd_ler(H, L, pr, te_u, te_obs, ms=1.0)
    trf = bposd_ler(H, L, pr, te_u, te_obs, ms=0.625)
    dt = time.perf_counter() - t0
    records.append(make_record("bb72_circuit_gru", 6, "compare", P, "test99",
                               {"gru": g, "bposd_inregime": inr, "bposd_transferred": trf, "shots": TEST}))
    print(f"{P:>6} {g:>9.4f} {inr:>22.4f} {trf:>26.4f}   "
          f"(GRU vs transferred {trf/g if g else 0:.2f}x; in-regime/GRU {g/inr if inr else 0:.2f}x; {dt:.0f}s)",
          flush=True)
    json.dump(records, open("results/ml_circuit_gru.json", "w"), indent=1)
print("wrote results/ml_circuit_gru.json", flush=True)
