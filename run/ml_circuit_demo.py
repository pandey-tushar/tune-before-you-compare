# Circuit-level end-to-end demonstration: the learned-vs-BP-OSD fairness trap in
# the regime real learned decoders use. We train an MLP decoder on circuit-level [[72,12,6]] (6 rounds) and
# compare it on identical test shots to BP-OSD at the in-regime-optimal tuning (ms=1.0, which IS the library
# default at circuit level) and at the code-capacity value naively transferred in (ms=0.625, suboptimal
# here). Same success metric for all three: predict all 12 logical observables correctly.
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
ROUNDS = 6


class MLP(nn.Module):
    def __init__(self, din, dout, width=512, depth=4):
        super().__init__()
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(train_syn, train_obs, din, dout, steps=12000, batch=4096):
    rng = np.random.default_rng(1)
    model = MLP(din, dout)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(train_syn)
    model.train()
    for step in range(steps):
        idx = rng.integers(0, n, batch)
        x = torch.from_numpy(train_syn[idx].astype(np.float32))
        y = torch.from_numpy(train_obs[idx].astype(np.float32))
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        if step % 4000 == 0:
            print(f"    [step {step}] loss {loss.item():.4f}", flush=True)
    return model


def ml_ler(model, syn, obs):
    model.eval()
    with torch.no_grad():
        pred = (model(torch.from_numpy(syn.astype(np.float32))) > 0).numpy().astype(np.uint8)
    return (pred != obs.astype(np.uint8)).any(axis=1).mean()


def bposd_ler(H, L, pr, syn, obs, ms):
    dec = make_decoder("bposd0", H, list(pr), max_iter=60, osd_order=0, ms_scaling_factor=ms)
    fails = 0
    for i in range(len(syn)):
        eh = dec.decode(syn[i]).astype(np.uint8)
        if ((L @ eh) % 2 != obs[i]).any():
            fails += 1
    return fails / len(syn)


print("Circuit-level learned-vs-BP-OSD demonstration on [[72,12,6]] (6 rounds)")
print(f"{'p':>6} {'MLP':>9} {'BP-OSD in-regime(1.0)':>22} {'BP-OSD transferred(0.625)':>26}")
records, TRAIN, TEST = [], 200000, 4000
for P in (0.002, 0.003):
    circ = build_bb_memory_circuit(Hx, Hz, rounds=ROUNDS, p=P)
    H, L, pr = dem_to_matrices(circ.detector_error_model(decompose_errors=False))
    din, dout = H.shape[0], L.shape[0]
    tr_syn, tr_obs = circ.compile_detector_sampler(seed=1).sample(shots=TRAIN, separate_observables=True)
    model = train_mlp(tr_syn.astype(np.uint8), tr_obs.astype(np.uint8), din, dout)
    te_syn, te_obs = circ.compile_detector_sampler(seed=99).sample(shots=TEST, separate_observables=True)
    te_syn = te_syn.astype(np.uint8)
    t0 = time.perf_counter()
    ml = float(ml_ler(model, te_syn, te_obs))
    inr = bposd_ler(H, L, pr, te_syn, te_obs, ms=1.0)
    trf = bposd_ler(H, L, pr, te_syn, te_obs, ms=0.625)
    dt = time.perf_counter() - t0
    records.append(make_record("bb72_circuit_mldemo", 6, "compare", P, "test99",
                               {"ml": ml, "bposd_inregime": inr, "bposd_transferred": trf, "shots": TEST}))
    print(f"{P:>6} {ml:>9.4f} {inr:>22.4f} {trf:>26.4f}   "
          f"(MLP vs transferred {trf/ml if ml else 0:.2f}x; in-regime/MLP {ml/inr if inr else 0:.2f}x; {dt:.0f}s)",
          flush=True)
    json.dump(records, open("results/ml_circuit_demo.json", "w"), indent=1)
print("wrote results/ml_circuit_demo.json", flush=True)
