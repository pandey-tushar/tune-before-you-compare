# End-to-end demonstration: a learned decoder's apparent advantage over BP-OSD depends
# on whether the BP-OSD baseline is fairly tuned. We train a small MLP decoder for code-capacity
# [[144,12,12]] and compare its logical error rate against BP-OSD at the library default (ms=1.0) and the
# fair tuning (ms=0.625), on identical test data with an identical success metric (predict logical class
# label = lx @ e; success iff all 12 logical bits correct).
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix

from dcb.codes import build_bb_144_12_12, css_logicals
from dcb.decoders import make_decoder

torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))

Hx, Hz = build_bb_144_12_12()
lx, _ = css_logicals(Hx, Hz)            # X-logicals: label(e) = lx @ e mod 2 (12 bits)
n = Hx.shape[1]
HxT = Hx.T.astype(np.uint8)
lxT = lx.T.astype(np.uint8)
SYN, LOG = Hx.shape[0], lx.shape[0]      # 72, 12


def sample(N, p, rng):
    e = (rng.random((N, n)) < p).astype(np.uint8)
    s = (e @ HxT) % 2
    label = (e @ lxT) % 2
    return e, s.astype(np.float32), label.astype(np.float32)


class MLP(nn.Module):
    def __init__(self, width=512, depth=4):
        super().__init__()
        layers, d = [], SYN
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers += [nn.Linear(d, LOG)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(p, steps=12000, batch=4096):
    rng = np.random.default_rng(1)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for step in range(steps):
        _, s, label = sample(batch, p, rng)
        opt.zero_grad()
        loss = loss_fn(model(torch.from_numpy(s)), torch.from_numpy(label))
        loss.backward()
        opt.step()
        sched.step()
        if step % 4000 == 0:
            print(f"    [p={p} step {step}] loss {loss.item():.4f}", flush=True)
    return model


def ml_ler(model, s, label):
    model.eval()
    with torch.no_grad():
        pred = (model(torch.from_numpy(s)) > 0).numpy().astype(np.uint8)
    wrong = (pred != label.astype(np.uint8)).any(axis=1)
    return wrong.mean()


def bposd_ler(e_test, s_test_uint, label, ms, p):
    dec = make_decoder("bposd_cs", Hx, [p] * n, max_iter=60, osd_order=7, ms_scaling_factor=ms)
    fails = 0
    for i in range(len(e_test)):
        eh = dec.decode(s_test_uint[i]).astype(np.uint8)
        if not ((eh @ lxT) % 2 == label[i].astype(np.uint8)).all():
            fails += 1
    return fails / len(e_test)


import json
from dcb.provenance import make_record

print("Learned-vs-BP-OSD fairness demonstration on [[144,12,12]] code-capacity")
print(f"{'p':>5} {'MLP':>9} {'BP-OSD default':>15} {'BP-OSD fair':>12} | apparent ML win vs default / real gap vs fair")
records, TEST = [], 20000
for P in (0.03, 0.04):
    model = train_mlp(P)
    rng = np.random.default_rng(99)        # test seed disjoint from train
    e_t, s_t, label = sample(TEST, P, rng)
    s_uint = (e_t @ HxT % 2).astype(np.uint8)
    t0 = time.perf_counter()
    ml = ml_ler(model, s_t, label)
    de = bposd_ler(e_t, s_uint, label, ms=1.0, p=P)
    fa = bposd_ler(e_t, s_uint, label, ms=0.625, p=P)
    dt = time.perf_counter() - t0
    win_vs_default = de / ml if ml > 0 else float("inf")
    gap_vs_fair = ml / fa if fa > 0 else float("inf")
    records.append(make_record("bb144_mldemo", 12, "compare", P, "test99",
                               {"ml": float(ml), "bposd_default": float(de), "bposd_fair": float(fa),
                                "shots": TEST}))
    print(f"{P:>5} {ml:>9.4f} {de:>15.4f} {fa:>12.4f} | "
          f"ML looks {win_vs_default:.2f}x better than default; fair is {gap_vs_fair:.0f}x better than ML ({dt:.0f}s)",
          flush=True)
with open("results/ml_demo.json", "w") as f:
    json.dump(records, f, indent=1)
print("wrote results/ml_demo.json", flush=True)
