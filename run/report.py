# Report generator: turn results/frontier.json into RESULTS.md tables + figures.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dcb.analysis import aggregate, binom_se, load, two_prop_z
from dcb.decoders import UNIVERSAL_KINDS

PRETTY = {"bp": "plain BP", "bposd0": "BP+OSD-0", "bposd_cs": "BP+OSD-cs", "bplsd": "BP-LSD",
          "mwpm": "MWPM"}
records = load("results/frontier.json")
if os.path.exists("results/bb_codecap_ext.json"):
    records += load("results/bb_codecap_ext.json")   # extra code-capacity p-points (item 4)
# NB: circuit-level files (circuit_*.json) are deliberately NOT merged here - different noise model;
# they are aggregated separately in §4/§4.1 and must never be pooled with code-capacity.
agg = aggregate(records)
ver = records[0]["versions"]
ghash = records[0]["git_hash"]

BB = [("bb72", 6, "[[72,12,6]]"), ("bb144", 12, "[[144,12,12]]"), ("bb288", 18, "[[288,12,18]]")]
BB_PS = sorted({p for (f, d, k, p) in agg if f.startswith("bb")})
SURF_D = sorted({d for (f, d, k, p) in agg if f == "surface"})

lines = []
W = lines.append
W("# RESULTS - universal-decoder cost/accuracy frontier")
W("")
W(f"Provenance: git `{ghash}` | stim {ver['stim']} | pymatching {ver['pymatching']} | "
  f"ldpc {ver['ldpc']} | numpy {ver['numpy']}. Rows aggregate seeds 0-2; ± is std across seeds "
  "unless marked CI (binomial). Surface universal decoders use the **undecomposed** hyperedge DEM.")
W("")
W("**What is machine-independent here, and what is not** (per independent review): the reproducible "
  "metric is the universal decoders' **BP operation-count** = iter×nnz(H) and its scaling with code "
  "size. MWPM exposes no BP-iteration analogue, so the MWPM-vs-universal comparison is reported as "
  "**wall-clock µs/shot on this i7-1360P** and is explicitly *not* machine-independent. The op-count "
  "captures the BP stage shared by all universal decoders; OSD/LSD post-processing differs only in "
  "wall-clock and is reported separately (see VALIDATION.md).")
W("")
W("**Noise-model caveat:** the BB QLDPC results are **code-capacity** (bit-flip on data); the surface "
  "results are **circuit-level**. These are different noise models - the BB-vs-surface numbers are NOT "
  "under a common noise model and must not be compared head-to-head. Circuit-level BB is Phase-3 work.")
W("")
W("**Tuning:** all universal decoders use **frozen, held-out-tuned** hyperparameters (ms_scaling=0.625, "
  "osd_order=7, max_iter=60), selected on seed 99 - disjoint from the reported seeds 0-2 - by the "
  "protocol in TUNING_PROTOCOL.md. This is the tuning-fair frontier (spec §5).")
W("")

# --- BB table ---
W("## 1. Bivariate-bicycle QLDPC - code-capacity (MWPM categorically inapplicable: column weight 3)")
W("")
W("Logical error rate (mean over 3 seeds):")
W("")
W("| code | p | total shots | " + " | ".join(PRETTY[k] for k in UNIVERSAL_KINDS) + " |")
W("|" + "---|" * (len(UNIVERSAL_KINDS) + 3))
for fam, dist, label in BB:
    for p in BB_PS:
        a0 = agg.get((fam, dist, UNIVERSAL_KINDS[0], p))
        tot = a0["total_shots"] if a0 else 0
        cells = []
        for k in UNIVERSAL_KINDS:
            a = agg.get((fam, dist, k, p))
            cells.append(f"{a['ler_mean']:.4f}" if a else "-")
        W(f"| {label} | {p} | {tot} | " + " | ".join(cells) + " |")
W("")
pref = 0.03 if 0.03 in BB_PS else BB_PS[len(BB_PS) // 2]
W(f"Cost at p={pref} (op-count = BP message-updates/shot; non-convergence fraction; µs/shot):")
W("")
W("| code | decoder | LER | op-count/shot | non-conv frac | µs/shot |")
W("|---|---|---|---|---|---|")
for fam, dist, label in BB:
    for k in UNIVERSAL_KINDS:
        a = agg.get((fam, dist, k, pref))
        if a:
            W(f"| {label} | {PRETTY[k]} | {a['ler_mean']:.3f} | {a['ops_per_shot_mean']:.0f} "
              f"| {a['nonconverge_frac_mean']:.2f} | {a['us_per_shot_mean']:.0f} |")
W("")

# --- Surface table ---
W("## 2. Surface code - circuit-level p=0.006 (MWPM is the cheap, applicable baseline)")
W("")
W("LER shown with binomial 1σ CI; the CI sets the meaningful precision (surface universal decoders "
  "use fewer shots than MWPM, so their low-LER digits are noise - read the CI, not the 4th decimal).")
W("")
W("| d | decoder | LER ± 1σ | total shots | op-count/shot | µs/shot |")
W("|---|---|---|---|---|---|")
for d in SURF_D:
    am = agg.get(("surface", d, "mwpm", 0.006))
    if am:
        se = binom_se(am["ler_mean"], am["total_shots"])
        W(f"| {d} | MWPM | {am['ler_mean']:.4f}±{se:.4f} | {am['total_shots']} | - (no BP iter) "
          f"| {am['us_per_shot_mean']:.2f} |")
    for k in UNIVERSAL_KINDS:
        a = agg.get(("surface", d, k, 0.006))
        if a:
            se = binom_se(a["ler_mean"], a["total_shots"])
            W(f"| {d} | {PRETTY[k]} | {a['ler_mean']:.4f}±{se:.4f} | {a['total_shots']} "
              f"| {a['ops_per_shot_mean']:.0f} | {a['us_per_shot_mean']:.0f} |")
W("")

# --- headline ---
W("## 3. Headline")
W("")
W("**Machine-independent (op-count):** the universal decoders' BP op-count on the surface code scales")
op_scale = [agg.get(("surface", d, "bposd_cs", 0.006)) for d in SURF_D]
if all(op_scale):
    seq = " -> ".join(f"{a['ops_per_shot_mean']:.0f}" for a in op_scale)
    fac = op_scale[-1]["ops_per_shot_mean"] / op_scale[0]["ops_per_shot_mean"]
    W(f"  **{seq}** BP message-updates/shot across d={SURF_D[0]}->{SURF_D[-1]} (**{fac:.0f}×**), "
      "independent of clock speed.")
W("")
W("**Accuracy (honest, with significance):** with the frozen tuning, BP+OSD-cs is *matched-or-better* "
  "than MWPM on the surface code (z<0 => universal decoder more accurate):")
for d in SURF_D:
    am = agg.get(("surface", d, "mwpm", 0.006))
    ab = agg.get(("surface", d, "bposd_cs", 0.006))
    if am and ab:
        z = two_prop_z(ab["ler_mean"], ab["total_shots"], am["ler_mean"], am["total_shots"])
        verdict = ("BP+OSD-cs significantly better" if z < -1.96 else
                   "MWPM significantly better" if z > 1.96 else "tied (n.s.)")
        W(f"- d={d}: MWPM {am['ler_mean']:.4f} vs BP+OSD-cs {ab['ler_mean']:.4f} "
          f"(z={z:+.1f}, {verdict}).")
W("  -> Once tuned fairly, the universal decoder is **not less accurate** than MWPM here (better at d=7) "
  "- so the cost gap below is paid at **matched-or-better accuracy**, the cleanest form of the "
  "cost-of-universality. (The earlier 'MWPM more accurate' result was an under-tuning artifact; see "
  "finding 1.1.)")
W("")
W("**Wall-clock cost (this machine only, NOT machine-independent - MWPM has no op analogue):**")
for d in SURF_D:
    am = agg.get(("surface", d, "mwpm", 0.006))
    ab = agg.get(("surface", d, "bposd_cs", 0.006))
    if am and ab:
        mult = ab["us_per_shot_mean"] / am["us_per_shot_mean"]
        W(f"- surface d={d}: MWPM @ {am['us_per_shot_mean']:.2f} µs vs "
          f"BP+OSD-cs @ {ab['us_per_shot_mean']:.0f} µs - **{mult:.0f}× wall-clock**.")
W("")
W("**BB family boundary + below-threshold scaling (d=6/12/18, all k=12, BP+OSD-cs, p=0.01; ±1σ binomial):**")
fam_pts = []
for fam, dist, label in BB:
    a = agg.get((fam, dist, "bposd_cs", 0.01))
    if a:
        fam_pts.append((dist, label, a))
        W(f"- {label} (d={dist}): LER {a['ler_mean']:.4f}±{binom_se(a['ler_mean'], a['total_shots']):.4f}.")
if len(fam_pts) >= 2:
    a_lo, a_hi = fam_pts[0][2], fam_pts[-1][2]
    z = two_prop_z(a_lo["ler_mean"], a_lo["total_shots"], a_hi["ler_mean"], a_hi["total_shots"])
    mono = all(fam_pts[i][2]["ler_mean"] >= fam_pts[i + 1][2]["ler_mean"] for i in range(len(fam_pts) - 1))
    hi_fails = round(a_hi["ler_mean"] * a_hi["total_shots"])
    floor = hi_fails <= 5
    if mono:
        W(f"- With the **frozen tuning** (ms_scaling=0.625, see TUNING_PROTOCOL.md), LER falls "
          f"**monotonically** across the full d=6/12/18 family (pooled **z≈{z:.1f}** for d=6->d=18) - "
          f"clean below-threshold distance scaling. (Under the library-default ms_scaling=1.0 the "
          f"ordering inverted - a tuning artifact, now corrected; see finding 1.1.)")
        if floor:
            W(f"  - **Floor caveat:** d={fam_pts[-1][0]} reached {hi_fails}/{a_hi['total_shots']} failures "
              f"(LER < 5e-5, rule-of-3) - the d={fam_pts[-2][0]}->d={fam_pts[-1][0]} step is at the "
              f"shot-resolution floor, so monotonicity beyond d={fam_pts[-2][0]} is bounded by statistics, "
              f"not resolved. The well-resolved, solid claim is d=6->d=12 (z={two_prop_z(fam_pts[0][2]['ler_mean'], fam_pts[0][2]['total_shots'], fam_pts[1][2]['ler_mean'], fam_pts[1][2]['total_shots']):.1f}).")
    else:
        W(f"- Ordering is **NOT** monotonic across all three at this p (endpoint pooled z≈{z:.1f}); "
          f"the clean, tuning-robust claim is the d=6->d=12 crossing. (Larger codes are deep "
          f"sub-threshold here - see other p in §1.)")
hp = max((p for (f, d, k, p) in agg if f == "bb72"), default=0.05)
o72 = agg.get(("bb72", 6, "bposd_cs", hp))
o288 = agg.get(("bb288", 18, "bposd_cs", hp))
if o72 and o288 and o288["ler_mean"] < o72["ler_mean"]:
    W(f"- Distance still strictly helps at the highest swept p={hp} (d=18 {o288['ler_mean']:.3f} < d=6 "
      f"{o72['ler_mean']:.3f}, well-separated), so **no pseudo-threshold crossover is observed up to "
      f"~{hp:.0%}** - the tuned code-capacity threshold is ≳{hp:.0%} (the curves could still converge "
      f"just past the swept range). Under the library-default ms=1.0 they crossed by p=0.03 - finding 1.1.")
W("- MWPM cannot run on any BB code (non-graphlike), so the universal-decoder op-count is the "
  "unavoidable cost of this family.")
W("")
# --- Section 4: circuit-level BB (Phase 3), if present ---
if os.path.exists("results/circuit_bb.json"):
    cagg = aggregate(load("results/circuit_bb.json"))
    cps = sorted({p for (f, d, k, p) in cagg})
    W("")
    W("## 4. Circuit-level BB [[72,12,6]] (Phase 3) - the genuinely expensive regime")
    W("")
    W("QLDPC under **circuit-level** depolarizing noise (6 rounds), via the published edge-colored CSS "
      "construction (arXiv:2109.14609; NOT Bravyi's optimized depth-7 - see finding 3.1). LER is per "
      "6-round memory experiment, shown with binomial 1σ CI (read the CI, not trailing digits). "
      "**We do not measure a pseudo-threshold** - that needs ≥2 distances, and we have only d=6; LER "
      "exceeds p at every measured point, so this unoptimized circuit performs well below the paper's "
      "0.8%-threshold optimized circuit, but we make no threshold claim.")
    W("")
    W("| p | plain BP | BP+OSD-0 | BP-LSD | BP+OSD-cs | µs/shot (OSD-0) |")
    W("|---|---|---|---|---|---|")
    for p in cps:
        cells = []
        for k in ("bp", "bposd0", "bplsd", "bposd_cs"):
            a = cagg.get(("bb72_circuit", 6, k, p))
            cells.append(f"{a['ler_mean']:.3f}±{binom_se(a['ler_mean'], a['total_shots']):.3f}" if a else "-")
        o = cagg.get(("bb72_circuit", 6, "bposd0", p))
        cells.append(f"{o['us_per_shot_mean']:.0f}" if o else "-")
        W(f"| {p} | " + " | ".join(cells) + " |")
    cs = cagg.get(("bb72_circuit", 6, "bposd_cs", 0.003))
    o3 = cagg.get(("bb72_circuit", 6, "bposd0", 0.003))
    if cs and o3:
        o_lo = cagg[("bb72_circuit", 6, "bposd0", cps[0])]["us_per_shot_mean"] / 1000
        o_hi = o3["us_per_shot_mean"] / 1000
        W("")
        W(f"- **Expensive regime:** OSD-0 is {min(o_lo, o_hi):.0f}-{max(o_lo, o_hi):.0f} ms/shot "
          f"(~1000-2600× code-capacity BB); BP+OSD-cs is {cs['us_per_shot_mean']/1000:.0f} ms/shot "
          f"(~{cs['us_per_shot_mean']/o3['us_per_shot_mean']:.0f}× OSD-0 for ~2× better LER).")
    ncs = [cagg[("bb72_circuit", 6, "bposd0", p)]["nonconverge_frac_mean"] for p in cps
           if ("bb72_circuit", 6, "bposd0", p) in cagg]
    if ncs:
        W(f"- **BP rarely converges here** (nonconverge_frac {min(ncs):.2f}->{max(ncs):.2f} as p rises): "
          f"plain BP fails (LER 0.37-0.82) and the great majority of shots fall through to OSD, so the BP "
          f"op-count is near-saturated and least informative here - the cost lives in the OSD stage. "
          f"Larger BB distances (d=12,18) circuit-level are compute-bound on this machine (finding 3.1).")
    W("")
if os.path.exists("results/circuit_bb_ext.json"):
    eagg = aggregate(load("results/circuit_bb_ext.json"))
    W("")
    W("### 4.1 Extensions")
    W("")
    tagg = (aggregate(load("results/circuit_d6_tight.json"))
            if os.path.exists("results/circuit_d6_tight.json") else {})
    pagg = (aggregate(load("results/threshold_parallel.json"))
            if os.path.exists("results/threshold_parallel.json") else {})

    def d6(p):                                  # best d=6 OSD-0 point across sources
        for src in (tagg, pagg, eagg):
            a = src.get(("bb72_circuit", 6, "bposd0", p))
            if a:
                return a
        return None

    pts = [(p, d6(p)) for p in (0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003)]
    pts = [(p, a) for p, a in pts if a]
    W("- **Full d=6 OSD-0 curve at ms=0.625** (8000 shots/point, supersedes the §4 low-shot OSD-0 column):")
    W("  " + "; ".join(f"p={p}: {a['ler_mean']:.4f}±{binom_se(a['ler_mean'], a['total_shots']):.4f}"
                        for p, a in pts) + ".")
    W("")

    magg = (aggregate(load("results/threshold_parallel_ms1.json"))
            if os.path.exists("results/threshold_parallel_ms1.json") else {})
    sweep6 = {r["p"]: {"ler_mean": r["metrics"]["ler"], "total_shots": r["metrics"]["shots"]}
              for r in (load("results/circuit_mssweep.json")
                        if os.path.exists("results/circuit_mssweep.json") else [])
              if r["metrics"].get("ms_scaling") == 1.0}

    def cbest(fam, d, p):                       # ms=1.0 scaling run, then the ms=1.0 d=6 sweep points
        a = magg.get((fam, d, "bposd0", p))
        if a:
            return a
        return sweep6.get(p) if d == 6 else None

    W("- **Resolved circuit-level distance family d=6/12/18** (OSD-0 at the circuit-level optimum ms=1.0, "
      "tuning_config_circuit.json, seeds from 1000; d=12 n=4000, d=18 n=640-1600; d=6 at p=0.002/0.003 from "
      "the ms=1.0 points of results/circuit_mssweep.json, n=2400):")
    W("  | p | d=6 [[72]] | d=12 [[144]] | d=18 [[288]] |")
    W("  |---|---|---|---|")
    for p in (0.0015, 0.002, 0.0025, 0.003):
        cells = []
        for d, fam in ((6, "bb72_circuit"), (12, "bb144_circuit"), (18, "bb288_circuit")):
            a = cbest(fam, d, p)
            cells.append(f"{a['ler_mean']:.4f}±{binom_se(a['ler_mean'], a['total_shots']):.4f}"
                         if a else "-")
        W(f"  | {p} | " + " | ".join(cells) + " |")
    W("  **LER decreases monotonically with distance at every measured p (0.0015-0.003), with every adjacent-"
      "distance gap statistically significant (pooled two-proportion z = 2.7-7.4)** - clean, resolved "
      "below-threshold distance scaling. The weakest gap, d=12 to d=18 at p=0.002 (z=2.7, one-sided Fisher "
      "exact p=0.002), rests on 0/1600 d=18 failures, an upper bound of 0.0023 (95% Clopper-Pearson). **No crossover is "
      "observed up to p=0.003**, so the circuit-level threshold (if one exists in this regime) is ≳0.3%. "
      "The same points at the transferred code-capacity ms=0.625 (results/threshold_parallel.json) have 2-16x "
      "higher LER wherever both runs record failures. The earlier preliminary 'suggestive crossing ~0.2-0.3%' "
      "was a low-statistics artifact: at ms=0.625 the n=120 d=12 point at p=0.003 read 0.258, statistically "
      "consistent with the resolved n=4000 value 0.196, which is below d=6's 0.217 (z=2.6). Cost: d=18 "
      "decode is 4-44 s/shot - the most expensive regime measured.")
    W("")
W("See VALIDATION.md (op-count faithfulness), MATCHED_ACCURACY.md (iso-LER cost), finding 3.1 (circuit-level BB).")

with open("RESULTS.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("wrote RESULTS.md")

# --- figures ---
os.makedirs("results", exist_ok=True)
plt.figure(figsize=(6, 4))
for fam, dist, label in BB:
    ys = [agg[(fam, dist, "bposd_cs", p)]["ler_mean"] for p in BB_PS]
    es = [binom_se(agg[(fam, dist, "bposd_cs", p)]["ler_mean"],
                   agg[(fam, dist, "bposd_cs", p)]["total_shots"]) for p in BB_PS]
    plt.errorbar(BB_PS, ys, yerr=es, fmt="o-", capsize=3, label=f"{label} (BP+OSD-cs)")
plt.xlabel("physical error rate p"); plt.ylabel("logical error rate")
plt.yscale("log"); plt.title("BB QLDPC below-threshold scaling"); plt.legend(); plt.grid(True, alpha=.3)
plt.tight_layout(); plt.savefig("results/fig1_bb_threshold.png", dpi=130); plt.close()

plt.figure(figsize=(6, 4))
ds = SURF_D
mw = [agg[("surface", d, "mwpm", 0.006)]["us_per_shot_mean"] for d in ds]
bo = [agg[("surface", d, "bposd_cs", 0.006)]["us_per_shot_mean"] for d in ds]
plt.plot(ds, mw, "s-", label="MWPM")
plt.plot(ds, bo, "o-", label="BP+OSD-cs (universal)")
plt.xlabel("code distance d"); plt.ylabel("µs/shot (wall-clock, this machine)")
plt.yscale("log"); plt.title("Surface-code decode cost vs distance"); plt.legend(); plt.grid(True, alpha=.3)
plt.tight_layout(); plt.savefig("results/fig2_surface_cost.png", dpi=130); plt.close()
print("wrote results/fig1_bb_threshold.png, results/fig2_surface_cost.png")
