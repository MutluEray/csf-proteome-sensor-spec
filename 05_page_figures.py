#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 05: explanatory figures for the project page (site palette).

    outputs/page/p1_tau_vs_sensor_lod.png   why tau fails on a lateral-flow-class sensor (real ELISA values)
    outputs/page/p2_cutoff_transfer.png     why AUC 0.83 becomes ~0.71 balanced accuracy at a new site
    outputs/page/p3_where_accuracy_goes.png the accuracy "ladder": mass spec -> sensor -> fixed cutoff -> bias
    outputs/page/p4_panel_stability.png     which proteins each held-out fold chose (all vs no-Kiel)
    outputs/page/thumb.png                  4:3 thumbnail for the projects index

Needs: 01, 02, 03 run with and without --no-kiel (reads outputs/ and outputs/nokiel/).
Run:   python3 05_page_figures.py
"""
import os
import json
import numpy as np
import pandas as pd
import logging
import matplotlib
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load, fold_prep, fast_auc, COHORTS, TAU

OUT = os.path.join("outputs", "page")
os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, RULE = "#15232D", "#33434D", "#56636B", "#D9DFDC"
TEAL, TEAL_W, AMBER = "#0B6B66", "#EAF4F2", "#B7791F"
plt.rcParams.update({"font.family": ["IBM Plex Sans", "DejaVu Sans"], "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 10.5})
K_SHOW = 7
COH_LABEL = {"Sweden": "Sweden", "MagdeburgKiel": "Magdeburg/Kiel", "Berlin": "Berlin"}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


X, meta, pinfo = load()
summ = pd.read_csv(os.path.join("outputs", "summary_by_k.csv"))
specs = pd.read_csv("sensor_specs.csv")
luminex_tau = float(specs[(specs.kind == "literature") & (specs.gene == "MAPT") &
                          specs.quantity.str.contains("LoD")].value.iloc[0])

# ---------- P1: tau against sensor detection limits
# Methods:
# 1. Each dot is one participant's CSF total tau measured by ELISA at the collection site (Bader et al. 2020, Dataset EV2).
# 2. Grouped by cohort and by the paper's biochemical classification (control vs AD).
# 3. Amber line: reference lateral-flow-class LoD (0.5 ng/mL = 500 pg/mL; AMH/PSA lateral-flow assays, see sensor_specs.csv).
# 4. Dashed grey: multiplex lab immunoassay LoD for tau (Luminex, from sensor_specs.csv); dotted: the 400 ng/L tau criterion of the AD label.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
rng = np.random.default_rng(0)
xt, xl = [], []
pos = 0
for c in COHORTS:
    for lab, col, name in [(0, MUTED, "control"), (1, TEAL, "AD")]:
        v = meta.loc[(meta.cohort == c) & (meta.label == lab), "ttau_ngL"].dropna().values
        ax.scatter(pos + rng.uniform(-0.18, 0.18, len(v)), v, s=11, color=col, alpha=0.75, lw=0)
        if len(v):
            ax.plot([pos - 0.25, pos + 0.25], [np.median(v)] * 2, color=INK, lw=1.4)
        xt.append(pos)
        xl.append(f"{COH_LABEL[c]}\n{name}")
        pos += 1
    pos += 0.6
ax.set_yscale("log")
ax.axhline(500, color=AMBER, lw=1.6)
ax.text(pos - 0.5, 500 * 1.12, "lateral-flow-class LoD (0.5 ng/mL)", color=AMBER, ha="right", fontsize=8.5)
ax.axhline(luminex_tau, color=MUTED, lw=1, ls="--")
ax.text(pos - 0.5, luminex_tau * 1.15, f"lab multiplex LoD ({luminex_tau:g} pg/mL)", color=MUTED, ha="right", fontsize=8.5)
ax.axhline(400, color=MUTED, lw=0.8, ls=":")
ax.set_xticks(xt)
ax.set_xticklabels(xl, fontsize=8.5)
ax.set_ylabel("CSF total tau, ELISA (pg/mL)")
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p1_tau_vs_sensor_lod.png"), dpi=220)
plt.close(fig)
tt = meta.dropna(subset=["ttau_ngL"])
print("P1  share of samples below 0.5 ng/mL tau: controls "
      f"{(tt[tt.label == 0].ttau_ngL < 500).mean():.2f}, AD {(tt[tt.label == 1].ttau_ngL < 500).mean():.2f}")

# ---------- P2: cutoff transfer
panels = json.load(open(os.path.join("outputs", "panels.json")))
cand = [c for c in X.columns if c.split("__")[0] != TAU]
# Methods:
# 1. Analysis A (tau excluded), L1 panel with k = 7, chosen and fitted on two cohorts, scored on the third (mass-spec values).
# 2. Histograms: panel score of held-out controls (grey) and AD (teal), one panel per held-out cohort.
# 3. Vertical line: the cutoff fixed on the two training cohorts (Youden index); sensitivity/specificity are at that cutoff.
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for ax, h in zip(axes, COHORTS):
    r = next(p for p in panels if p["analysis"] == "A" and p["method"] == "l1" and p["held"] == h and p["k"] == K_SHOW)
    P = fold_prep(X, meta, h, cand)
    f, coef, b0 = r["features"], np.array(r["coef"]), r["intercept"]
    s_tr = P["Ztr"][f].values @ coef + b0
    cand_t = np.unique(s_tr)
    j = [(s_tr[P["ytr"] == 1] >= t).mean() + (s_tr[P["ytr"] == 0] < t).mean() - 1 for t in cand_t]
    thr = cand_t[int(np.argmax(j))]
    s = P["Zte"][f].values @ coef + b0
    y = P["yte"]
    bins = np.linspace(min(s.min(), thr) - 0.5, max(s.max(), thr) + 0.5, 22)
    ax.hist(s[y == 0], bins=bins, color=MUTED, alpha=0.55, label="control")
    ax.hist(s[y == 1], bins=bins, color=TEAL, alpha=0.65, label="AD")
    ax.axvline(thr, color=AMBER, lw=1.8)
    sens, spec = (s[y == 1] >= thr).mean(), (s[y == 0] < thr).mean()
    ax.set_title(f"held out: {COH_LABEL[h]}", loc="left")
    ax.text(0.98, 0.97, f"AUC {fast_auc(y, s):.2f}\nsens {sens:.2f} · spec {spec:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    ax.set_xlabel("panel score")
    clean(ax)
    print(f"P2  {h}: AUC {fast_auc(y, s):.3f}, sens {sens:.2f}, spec {spec:.2f}")
axes[0].set_ylabel("participants")
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p2_cutoff_transfer.png"), dpi=220)
plt.close(fig)

# ---------- P3: where accuracy goes
# Methods:
# 1. Means over the 3 held-out cohorts (leave-one-cohort-out), analysis A.
# 2. AUC rows: mass-spec values, then the same models with values re-measured by a simulated sensor (CV 20%, reference LoD).
# 3. Balanced-accuracy rows: at a cutoff fixed on the training cohorts; then + simulated 20% and 30% per-protein site calibration bias.
# 4. Sensor rows: median of 50 noise draws per cohort. Teal = 7-protein L1 panel; dark = ALDOA+LDHB+PKM.
steps = [("ms_mean", "AUC · mass spec"), ("ref20_mean", "AUC · sensor, CV 20%"),
         ("ms_bacc_mean", "Bal. acc. · fixed cutoff, mass spec"), ("ref20_bacc_mean", "Bal. acc. · fixed cutoff, CV 20%"),
         ("bias20_bacc_mean", "Bal. acc. · + 20% calibration bias"), ("bias30_bacc_mean", "Bal. acc. · + 30% calibration bias")]
rows = {"l1": summ[(summ.analysis == "A") & (summ.method == "l1") & (summ.k == K_SHOW)].iloc[0],
        "cmp": summ[(summ.analysis == "A") & (summ.method == "cmp")].iloc[0]}


def ladder(ax, compact=False):
    yy = np.arange(len(steps))[::-1]
    for m, col, lab, dy in [("l1", TEAL, f"{K_SHOW}-protein panel (tau-free)", 0.12), ("cmp", INK, "ALDOA+LDHB+PKM", -0.12)]:
        vals = [rows[m][c] for c, _ in steps]
        ax.plot(vals, yy + dy, "-", color=col, lw=1, alpha=0.5)
        ax.scatter(vals, yy + dy, color=col, s=28 if not compact else 40, zorder=3, label=lab)
        if not compact:
            for v_, y_ in zip(vals, yy + dy):
                ax.text(v_ + 0.004, y_, f"{v_:.2f}", va="center", fontsize=7.5, color=col)
    ax.axvline(0.80, color=RULE, lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([s for _, s in steps], fontsize=8.5 if not compact else 9)
    ax.set_xlim(0.62, 0.88)
    ax.set_xlabel("mean over 3 held-out cohorts")
    clean(ax)


fig, ax = plt.subplots(figsize=(7.2, 3.4))
ladder(ax)
ax.axhline(3.5, color=AMBER, lw=1, ls="--")
ax.text(0.875, 3.6, "cutoff has to transfer to a new site", color=AMBER, ha="right", fontsize=8.5)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p3_where_accuracy_goes.png"), dpi=220)
plt.close(fig)

# thumbnail (same data, 4:3, no numbers)
# Methods:
# 1. Same values as p3_where_accuracy_goes.png (analysis A; 7-protein L1 panel vs ALDOA+LDHB+PKM), without number labels.
fig, ax = plt.subplots(figsize=(4.8, 3.6))
ladder(ax, compact=True)
ax.set_yticklabels(["MS", "CV 20%", "cutoff", "cutoff+CV", "+bias 20%", "+bias 30%"])
ax.axhline(3.5, color=AMBER, lw=1, ls="--")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "thumb.png"), dpi=200)
plt.close(fig)

# ---------- P4: panel stability
# Methods:
# 1. Analysis A, L1 panel with k = 7: the proteins chosen in each leave-one-cohort-out fold (named by the held-out cohort).
# 2. Left block: all 197 participants; right block: the 16 young Kiel controls removed.
# 3. Rows sorted by how many of the 6 folds chose the protein.
cols, sets = [], []
for tag, d in [("all", "outputs"), ("no Kiel", os.path.join("outputs", "nokiel"))]:
    sc = pd.read_csv(os.path.join(d, "scenarios.csv"))
    sc = sc[(sc.analysis == "A") & (sc.method == "l1") & (sc.k == K_SHOW) & (sc.scenario == "ms")]
    for h in COHORTS:
        f = sc[sc.held == h].features
        cols.append(f"{COH_LABEL[h]}\n({tag})")
        sets.append(set(p.split("__")[0] for p in f.iloc[0].split(";")) if len(f) else set())
prots = sorted(set().union(*sets), key=lambda p: (-sum(p in s for s in sets), p))
fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(prots) + 1.4))
for i, p in enumerate(prots):
    for j, s in enumerate(sets):
        ax.scatter(j + (0.4 if j >= 3 else 0), i, s=60, color=TEAL if p in s else "white",
                   edgecolor=TEAL if p in s else RULE, lw=1)
ax.set_yticks(range(len(prots)))
ax.set_yticklabels(prots, fontsize=8.5)
ax.invert_yaxis()
ax.set_xticks([j + (0.4 if j >= 3 else 0) for j in range(len(cols))])
ax.set_xticklabels(cols, fontsize=7.5)
ax.xaxis.tick_top()
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "p4_panel_stability.png"), dpi=220)
plt.close(fig)
print(f"P4  {len(prots)} distinct proteins across 6 folds; in >= 4 folds: "
      f"{[p for p in prots if sum(p in s for s in sets) >= 4]}")
print(f"figures written to {OUT}/")
