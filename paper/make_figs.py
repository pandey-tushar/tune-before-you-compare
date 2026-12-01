# Journal figures for the decoder-cost paper: vector PDFs, no in-figure titles (captions carry them).
import json, os, sys
from collections import defaultdict
REPO, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dcb.analysis import aggregate, binom_se, load
def wilson(l, n, z=1.96):
    k = l * n; c = (k + z * z / 2) / (n + z * z); h = z * ((k * (n - k) / n + z * z / 4) ** 0.5) / (n + z * z)
    return l - (c - h), (c + h) - l
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
R = lambda f: os.path.join(REPO, "results", f)

# Figure 1: regime dependence of the min-sum scaling optimum.
cc = json.load(open(R("mssweep_multiseed.json")))
by = defaultdict(list)
for r in cc: by[r["metrics"]["ms_scaling"]].append(r["metrics"]["ler"])
ms = sorted(by); mean = [float(np.mean(by[m])) for m in ms]
lo = [a - min(by[m]) for a, m in zip(mean, ms)]; hi = [max(by[m]) - a for a, m in zip(mean, ms)]
ck = json.load(open(R("circuit_mssweep.json"))); ck144 = json.load(open(R("circuit_mssweep_bb144.json")))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
a1.errorbar(ms, mean, yerr=[lo, hi], fmt="o-", color="#1f77b4", capsize=3)
a1.axvline(1.0, color="red", ls="--", alpha=.6); a1.set_yscale("log")
a1.set_xlabel("min-sum scaling factor"); a1.set_ylabel("logical error rate"); a1.grid(True, alpha=.3)
a1.text(0.02, 0.95, "(a)", transform=a1.transAxes, va="top", fontweight="bold")
for data, lab, sty in ((ck, "[[72,12,6]]", "-"), (ck144, "[[144,12,12]]", "--")):
    for p, mk, col in ((0.002, "s", "#ff7f0e" if sty == "-" else "#9467bd"), (0.003, "^", "#d62728" if sty == "-" else "#8c564b")):
        pts = sorted((r["metrics"]["ms_scaling"], r["metrics"]["ler"]) for r in data if r["p"] == p)
        a2.plot([m for m, _ in pts], [l for _, l in pts], mk + sty, color=col, label=f"{lab}, $p$={p}")
a2.axvline(1.0, color="red", ls="--", alpha=.6)
a2.set_xlabel("min-sum scaling factor"); a2.set_ylabel("logical error rate"); a2.grid(True, alpha=.3)
a2.legend(fontsize=8); a2.text(0.02, 0.95, "(b)", transform=a2.transAxes, va="top", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_regime.pdf")); plt.close(fig)

# Figure 2: surface-code wall-clock cost.
recs = load(R("frontier.json"))
if os.path.exists(R("bb_codecap_ext.json")): recs += load(R("bb_codecap_ext.json"))
agg = aggregate(recs)
ds = sorted({d for (f, d, k, p) in agg if f == "surface"})
plt.figure(figsize=(4.6, 3.4))
plt.plot(ds, [agg[("surface", d, "mwpm", 0.006)]["us_per_shot_mean"] for d in ds], "s-", label="MWPM")
plt.plot(ds, [agg[("surface", d, "bposd_cs", 0.006)]["us_per_shot_mean"] for d in ds], "o-", label="BP+OSD-cs")
plt.xticks(ds); plt.xlabel("code distance $d$"); plt.ylabel(r"wall-clock per shot ($\mu$s)")
plt.yscale("log"); plt.legend(); plt.grid(True, alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_surface_cost.pdf")); plt.close()

# Figure 3: BB code-capacity scaling.
BB = [("bb72", 6, "[[72,12,6]]"), ("bb144", 12, "[[144,12,12]]"), ("bb288", 18, "[[288,12,18]]")]
ps = sorted({p for (f, d, k, p) in agg if f.startswith("bb")})
plt.figure(figsize=(4.8, 3.5))
for fam, dist, lab in BB:
    pp, ys, es = [], [], []
    for p in ps:
        a = agg[(fam, dist, "bposd_cs", p)]
        if a["ler_mean"] > 0:
            pp.append(p); ys.append(a["ler_mean"]); es.append(binom_se(a["ler_mean"], a["total_shots"]))
    plt.errorbar(pp, ys, yerr=es, fmt="o-", capsize=3, label=lab)
plt.xlabel("physical error rate $p$"); plt.ylabel("logical error rate"); plt.yscale("log")
plt.legend(fontsize=8); plt.grid(True, alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_bb_codecap.pdf")); plt.close()

# Figure 4: circuit-level BB distance scaling at ms=1.0.
th = json.load(open(R("threshold_parallel_ms1.json")))
pts = {(r["distance"], r["p"]): (r["metrics"]["ler"], r["metrics"]["shots"]) for r in th}
for r in ck:
    if r["metrics"]["ms_scaling"] == 1.0: pts[(6, r["p"])] = (r["metrics"]["ler"], r["metrics"]["shots"])
plt.figure(figsize=(4.8, 3.5))
for d, lab in ((6, "[[72,12,6]]"), (12, "[[144,12,12]]"), (18, "[[288,12,18]]")):
    xs = sorted(p for (dd, p) in pts if dd == d)
    xv = [p for p in xs if pts[(d, p)][0] > 0]
    ws = [wilson(*pts[(d, p)]) for p in xv]
    plt.errorbar(xv, [pts[(d, p)][0] for p in xv], yerr=[[w[0] for w in ws], [w[1] for w in ws]], fmt="o-", capsize=3, label=lab)
    for p in xs:
        if pts[(d, p)][0] == 0:
            plt.plot([p], [1 - 0.025 ** (1.0 / pts[(d, p)][1])], "v", color=plt.gca().lines[-1].get_color())
plt.xticks([0.0015, 0.002, 0.0025, 0.003], ["0.0015", "0.002", "0.0025", "0.003"]); plt.ylim(1e-4, 0.3)
plt.xlabel("physical error rate $p$"); plt.ylabel("logical error rate"); plt.yscale("log")
plt.legend(fontsize=8); plt.grid(True, alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_bb_circuit.pdf")); plt.close()

# Figure 5: learned decoder versus BP-OSD at two tunings.
ml = sorted((x["p"], x["metrics"]) for x in json.load(open(R("ml_demo.json"))))
x = np.arange(len(ml)); w = 0.27
plt.figure(figsize=(4.8, 3.4))
plt.bar(x - w, [m["ml"] for _, m in ml], w, label="MLP decoder", color="#d62728")
plt.bar(x, [m["bposd_default"] for _, m in ml], w, label="BP-OSD, ms = 1.0", color="#7f7f7f")
plt.bar(x + w, [m["bposd_fair"] for _, m in ml], w, label="BP-OSD, ms = 0.625", color="#2ca02c")
plt.yscale("log"); plt.xticks(x, [f"$p$={p}" for p, _ in ml]); plt.ylabel("logical error rate")
plt.legend(fontsize=8, loc="upper left"); plt.grid(True, axis="y", alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig5_ml.pdf")); plt.close()
print({k: v for k, v in sorted(pts.items())})
print(ml)
