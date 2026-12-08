#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 04: figures from 02/03 outputs.

    fig1_auc_vs_k.png          held-out AUC vs panel size: mass-spec precision vs sensor (CV 20%, ref LoD)
    fig2_spec_heatmap_<m>.png  analysis A: mean held-out AUC over CV x LoD, one panel per k (0.80 contour)
    fig3_required_spec.png     analysis A: largest CV and largest LoD keeping AUC >= 0.80, per k
    fig4_scenarios.png         most noise-tolerant panel vs the ALDOA/LDHB/PKM comparator across scenarios

Run:  python3 04_figures.py            (or --no-kiel / --lod-floor to read those output folders)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join("outputs", "nokiel" if "--no-kiel" in sys.argv else "")
if "--lod-floor" in sys.argv:
    D = os.path.join(D, "lodfloor")
summ = pd.read_csv(os.path.join(D, "summary_by_k.csv"))
scn = pd.read_csv(os.path.join(D, "scenarios.csv"))
COL = {"l1": "#0B6B66", "fwd": "#B7791F", "cmp": "#15232D"}
NAME = {"l1": "L1 path", "fwd": "forward selection", "cmp": "ALDOA+LDHB+PKM"}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------- Fig 1
# Methods:
# 1. Panels chosen on two cohorts, tested on the third (leave-one-cohort-out); values are means over the 3 held-out cohorts.
# 2. Solid: mass-spec precision with 95% bootstrap interval (held-out subjects resampled).
# 3. Dashed: same trained models, held-out values re-measured by a simulated sensor (CV 20%, reference LoD); median of 50 noise draws.
# 4. A = MAPT excluded (label is built from ELISA tau); B = all proteins. Grey line = AUC 0.80.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, a in zip(axes, ["A", "B"]):
    for m in ["l1", "fwd"]:
        g = summ[(summ.analysis == a) & (summ.method == m)].sort_values("k")
        if g.empty:
            continue
        ax.plot(g.k, g.ms_mean, c=COL[m], label=f"{NAME[m]} · mass spec")
        ax.fill_between(g.k, g.ms_ci_lo, g.ms_ci_hi, color=COL[m], alpha=0.15, lw=0)
        ax.plot(g.k, g.ref20_mean, c=COL[m], ls="--", label=f"{NAME[m]} · sensor CV 20%")
    c = summ[(summ.analysis == a) & (summ.method == "cmp")]
    if len(c):
        ax.errorbar(c.k.values, c.ms_mean.values,
                    yerr=[(c.ms_mean - c.ms_ci_lo).values, (c.ms_ci_hi - c.ms_mean).values],
                    fmt="o", c=COL["cmp"], label=NAME["cmp"] + " · mass spec")
        ax.plot(c.k.values, c.ref20_mean.values, "o", mfc="white", c=COL["cmp"], label=NAME["cmp"] + " · sensor")
    ax.axhline(0.80, c="grey", lw=0.8)
    ax.set_title("A: tau excluded" if a == "A" else "B: all proteins (circular)", fontsize=10)
    ax.set_xlabel("proteins in panel (k)")
    ax.set_xticks(range(1, 11))
    clean(ax)
axes[0].set_ylabel("held-out AUC (mean of 3 cohorts)")
axes[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(D, "fig1_auc_vs_k.png"), dpi=200)
plt.close(fig)

# ---------- Fig 2
# Methods:
# 1. Analysis A panels, each k; held-out cohort values re-measured with sensor CV (rows) and LoD (columns, fraction of cohort median; 0 = none).
# 2. Cell = mean over the 3 held-out cohorts of the median AUC over 50 noise draws.
# 3. White contour = AUC 0.80.
import glob
for path in sorted(glob.glob(os.path.join(D, "sweep", "grid_A_*.csv"))):
    m = os.path.basename(path).split("_")[-1][:-4]
    if m == "cmp":
        continue
    g = pd.read_csv(path)
    gm = g.groupby(["k", "cv", "lod"])["auc"].agg(["mean", "count"]).reset_index()
    gm = gm[gm["count"] == 3]
    ks = sorted(gm.k.unique())
    if not ks:
        continue
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), sharex=True, sharey=True)
    cvs, lods = sorted(gm.cv.unique()), sorted(gm.lod.unique())
    for ax, k in zip(axes.flat, range(1, 11)):
        sub = gm[gm.k == k]
        if sub.empty:
            ax.axis("off")
            continue
        M = sub.pivot(index="cv", columns="lod", values="mean").reindex(index=cvs, columns=lods).values
        im = ax.imshow(M, origin="lower", aspect="auto", vmin=0.5, vmax=1.0, cmap="viridis")
        if np.nanmax(M) >= 0.8 and np.nanmin(M) < 0.8:
            ax.contour(M, levels=[0.8], colors="white", linewidths=1)
        ax.set_title(f"k = {k}", fontsize=9)
    for ax in axes[1]:
        ax.set_xticks(range(len(lods)))
        ax.set_xticklabels([f"{q:g}" for q in lods], rotation=90, fontsize=7)
        ax.set_xlabel("LoD (× median)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(cvs)))
        ax.set_yticklabels([f"{int(c*100)}%" for c in cvs], fontsize=7)
        ax.set_ylabel("sensor CV", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, label="held-out AUC")
    fig.suptitle(f"Analysis A (tau excluded), {NAME[m]}", fontsize=10)
    fig.savefig(os.path.join(D, f"fig2_spec_heatmap_{m}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

# ---------- Fig 3
# Methods:
# 1. From the Fig 2 grids (analysis A): for each k, the largest sensor CV that keeps mean held-out AUC >= 0.80 with no LoD,
# 2. and the largest LoD (fraction of cohort median) that keeps AUC >= 0.80 at CV 5%.
# 3. Missing points = no grid cell reaches 0.80 for that k.
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for m in ["l1", "fwd", "cmp"]:
    g = summ[(summ.analysis == "A") & (summ.method == m)].sort_values("k")
    if g.empty:
        continue
    st = "o" if m == "cmp" else "-o"
    ax[0].plot(g.k, 100 * g.max_cv_no_lod, st, c=COL[m], ms=4, label=NAME[m])
    ax[1].plot(g.k, g.max_lod_at_cv5, st, c=COL[m], ms=4, label=NAME[m])
ax[0].set_ylabel("largest sensor CV (%)")
ax[1].set_ylabel("largest LoD (× cohort median)")
ax[1].set_yscale("symlog", linthresh=0.01)
for a_ in ax:
    a_.set_xlabel("proteins in panel (k)")
    a_.set_xticks(range(1, 11))
    clean(a_)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("Sensor spec that keeps held-out AUC ≥ 0.80 (analysis A)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(D, "fig3_required_spec.png"), dpi=200)
plt.close(fig)

# ---------- Fig 4
# Methods:
# 1. Analysis A. Most noise-tolerant panel = largest share of the CV x LoD grid with AUC >= 0.80 (ties: smaller k), vs the ALDOA/LDHB/PKM comparator.
# 2. Left: held-out AUC; right: balanced accuracy at a cutoff fixed on the training cohorts (Youden, mass-spec precision).
# 3. Bars = mean over 3 held-out cohorts of the median over 50 noise draws; dots = each held-out cohort.
# 4. Scenarios: mass spec; sensor CV 10% / 20% with reference LoD; + site calibration bias 10-30%; + cross-reactivity 1% / 5%.
cand = summ[(summ.analysis == "A") & (summ.method != "cmp")].sort_values(["tolerance_area", "k"], ascending=[False, True])
if len(cand):
    top = cand.iloc[0]
    order = ["ms", "ref10", "ref20", "bias10", "bias20", "bias30", "xreact1", "xreact5"]
    labels = ["mass spec", "CV 10%", "CV 20%", "+bias 10%", "+bias 20%", "+bias 30%", "+xreact 1%", "+xreact 5%"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, metric, ylab in zip(axes, ["auc", "bacc"], ["held-out AUC", "balanced accuracy (fixed cutoff)"]):
        if metric not in scn.columns:
            ax.axis("off")
            continue
        for off, (m, k, lab) in zip([-0.2, 0.2], [(top.method, int(top.k), f"{NAME[top.method]}, k = {int(top.k)}"),
                                                 ("cmp", 3, NAME["cmp"])]):
            g = scn[(scn.analysis == "A") & (scn.method == m) & (scn.k == k)]
            if g.empty:
                continue
            means = [g[g.scenario == s_][metric].mean() for s_ in order]
            ax.bar(np.arange(len(order)) + off, means, width=0.38, color=COL[m], alpha=0.8, label=lab)
            for i, s_ in enumerate(order):
                vals = g[g.scenario == s_][metric].values
                ax.plot(np.full(len(vals), i + off), vals, "k.", ms=3)
        ax.axhline(0.80, c="grey", lw=0.8)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
        ax.set_ylabel(ylab)
        ax.set_ylim(0.4, 1.0)
        clean(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(D, "fig4_scenarios.png"), dpi=200)
    plt.close(fig)

# ---------- selection frequency (which proteins recur across held-out folds)
sel = scn[(scn.analysis == "A") & (scn.method == "l1") & (scn.scenario == "ms") & (scn.k >= 6)]
if len(sel):
    rows = []
    for k, g in sel.groupby("k"):
        cnt = {}
        for f in g.features:
            for p in f.split(";"):
                cnt[p] = cnt.get(p, 0) + 1
        for p, c in cnt.items():
            rows.append(dict(k=k, protein=p.split("__")[0], folds_selected=c))
    freq = pd.DataFrame(rows).sort_values(["k", "folds_selected", "protein"], ascending=[True, False, True])
    freq.to_csv(os.path.join(D, "selection_frequency_A_l1.csv"), index=False)
    print("Proteins chosen in >= 2 of 3 folds (analysis A, L1, k = 6..10):")
    print(freq[freq.folds_selected >= 2].to_string(index=False))
print(f"figures written to {D}/")
