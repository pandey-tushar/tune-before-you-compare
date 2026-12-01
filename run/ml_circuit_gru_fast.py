# Fast feasibility probe for the circuit-level GRU decoder (p=0.003 only). Trains a light bidirectional GRU
# over the 6 syndrome rounds of [[72,12,6]] and reports its LER on the SAME test set (seed 99, n=4000) used
# for the stored BP-OSD baselines, so we reuse those (in-regime ms=1.0 -> 0.1207, transferred ms=0.625 ->
# 0.2092) instead of recomputing. Goal: does a recurrent decoder land below the mis-tuned baseline (0.209)?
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

torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
Hx, Hz = build_bb_72_12_6()
ROUNDS, CHECKS, P = 6, 72, 0.003
INREGIME, TRANSFERRED = 0.1207, 0.2092


class GRUDec(nn.Module):
    def __init__(self, checks, k, hidden=128, layers=2):
        super().__init__()
        self.gru = nn.GRU(checks, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=0.1 if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 128), nn.ReLU(), nn.Linear(128, k))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


circ = build_bb_memory_circuit(Hx, Hz, rounds=ROUNDS, p=P)
H, L, pr = dem_to_matrices(circ.detector_error_model(decompose_errors=False))
coords = circ.get_detector_coordinates()
perm = np.array(sorted(coords, key=lambda i: (coords[i][-1], coords[i][0])))


def to_seq(syn):
    return syn[:, perm].reshape(-1, ROUNDS, CHECKS).astype(np.float32)


tr_syn, tr_obs = circ.compile_detector_sampler(seed=1).sample(shots=150000, separate_observables=True)
tr_x, tr_y = to_seq(tr_syn.astype(np.uint8)), tr_obs.astype(np.uint8)
model = GRUDec(CHECKS, L.shape[0])
opt = torch.optim.Adam(model.parameters(), lr=1.2e-3)
steps = 6000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
loss_fn = nn.BCEWithLogitsLoss()
rng = np.random.default_rng(1)
t0 = time.perf_counter()
model.train()
for step in range(steps):
    idx = rng.integers(0, len(tr_x), 2048)
    opt.zero_grad()
    loss = loss_fn(model(torch.from_numpy(tr_x[idx])), torch.from_numpy(tr_y[idx].astype(np.float32)))
    loss.backward()
    opt.step()
    sched.step()
    if step % 1000 == 0:
        print(f"  [step {step}] loss {loss.item():.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

te_syn, te_obs = circ.compile_detector_sampler(seed=99).sample(shots=4000, separate_observables=True)
model.eval()
with torch.no_grad():
    pred = (model(torch.from_numpy(to_seq(te_syn.astype(np.uint8)))) > 0).numpy().astype(np.uint8)
gru = float((pred != te_obs.astype(np.uint8)).any(axis=1).mean())
print(f"\nGRU LER (p={P}, test seed 99, n=4000): {gru:.4f}")
print(f"  vs BP-OSD transferred (0.625): {TRANSFERRED}  -> GRU {'BEATS' if gru < TRANSFERRED else 'loses to'} it")
print(f"  vs BP-OSD in-regime (1.0):     {INREGIME}  -> GRU {'BEATS' if gru < INREGIME else 'loses to'} it")
print(f"  train time {time.perf_counter()-t0:.0f}s")
