#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 06: data for the interactive sensor-spec explorer.

For analysis A (tau excluded), L1 panels k = 1..10 and the ALDOA+LDHB+PKM comparator,
re-measures each held-out cohort with a simulated sensor over a full grid:
    CV    5,10,15,20,25,30,40 %
    LoD   0 (none), .01 .. 5  x cohort median
    bias  0, 10, 20, 30 %   (per-protein site calibration offset, log-normal)
and stores, per cell, the median over 30 noise draws of
    held-out AUC and balanced accuracy at the training-cohort cutoff (Youden, MS precision),
for each held-out cohort. Same sensor model as 03_noise_sweep.py (excess noise over MS CV,
LoD floor -> LoD/sqrt2).

Output: demo/demo_data.js   (window.N4DATA = {...}; read by demo/sensor_spec_explorer.html)

Run:  python3 06_export_demo.py            (after 02; ~1-2 min)
"""
import os
import json
import zlib
import numpy as np
from common import load, fold_prep, fast_auc, COHORTS, TAU

CVS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
LODS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00]
BIASES = [0.0, 0.10, 0.20, 0.30]
D = 30
os.makedirs("demo", exist_ok=True)


def sensor(v, eps, cv, cv_ms, lod, bias=None):
    s2 = np.maximum(0.0, np.log1p(cv ** 2) - np.log1p(cv_ms ** 2))
    s = np.sqrt(s2)
    vn = v[None] * np.exp(s * eps - s2 / 2.0)
    if bias is not None:
        vn = vn * bias[:, None, :]
    if lod > 0:
        vn = np.where(vn < lod, lod / np.sqrt(2.0), vn)
    return np.log2(np.maximum(vn, 1e-12))


def youden(s, y):
    cand = np.unique(s)
    j = [(s[y == 1] >= t).mean() + (s[y == 0] < t).mean() - 1 for t in cand]
    return float(cand[int(np.argmax(j))])


def main():
    X, meta, pinfo = load()
    panels = json.load(open(os.path.join("outputs", "panels.json")))
    cvms_map = dict(zip(pinfo["col"], pinfo["cv_inter"].fillna(0.0)))
    cand = [c for c in X.columns if c.split("__")[0] != TAU]
    preps = {h: fold_prep(X, meta, h, cand) for h in COHORTS}

    sel = [r for r in panels if r["analysis"] == "A" and r["method"] in ("l1", "cmp")]
    out = {"cvs": CVS, "lods": LODS, "biases": BIASES, "cohorts": COHORTS,
           "n": {h: [int((preps[h]["yte"] == 0).sum()), int((preps[h]["yte"] == 1).sum())] for h in COHORTS},
           "panels": {}}
    for r in sel:
        key = "cmp" if r["method"] == "cmp" else f"k{r['k']}"
        P = preps[r["held"]]
        feats, coef, b0 = r["features"], np.array(r["coef"]), r["intercept"]
        mu, sd = P["mu"][feats].values, P["sd"][feats].values
        v = 2.0 ** P["Xte_raw"][feats].values
        y = P["yte"]
        cv_ms = np.array([cvms_map.get(f, 0.0) for f in feats])
        thr = youden(P["Ztr"][feats].values @ coef + b0, P["ytr"])
        rng = np.random.default_rng(zlib.crc32(f"demo|{key}|{r['held']}".encode()))
        eps = rng.standard_normal((D, *v.shape))
        z = rng.standard_normal((D, len(feats)))
        auc = np.zeros((len(BIASES), len(CVS), len(LODS)))
        bac = np.zeros_like(auc)
        for bi, b in enumerate(BIASES):
            bias = np.exp(z * np.log1p(b)) if b > 0 else None
            for ci, cv in enumerate(CVS):
                for li, lod in enumerate(LODS):
                    S = ((sensor(v, eps, cv, cv_ms, lod, bias) - mu) / sd) @ coef + b0
                    auc[bi, ci, li] = np.nanmedian(fast_auc(y, S))
                    sens = (S[:, y == 1] >= thr).mean(1)
                    spec = (S[:, y == 0] < thr).mean(1)
                    bac[bi, ci, li] = np.median((sens + spec) / 2)
        ms_S = ((np.log2(v) - mu) / sd) @ coef + b0
        ent = out["panels"].setdefault(key, {"folds": {}})
        ent["folds"][r["held"]] = {
            "features": [f.split("__")[0] for f in feats],
            "auc": np.round(auc, 3).tolist(), "bacc": np.round(bac, 3).tolist(),
            "ms_auc": round(float(fast_auc(y, ms_S)), 3),
            "ms_bacc": round(float(((ms_S[y == 1] >= thr).mean() + (ms_S[y == 0] < thr).mean()) / 2), 3),
        }
        print(f"{key:4s} {r['held']:14s} done")
    with open(os.path.join("demo", "demo_data.js"), "w") as f:
        f.write("window.N4DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"wrote demo/demo_data.js ({os.path.getsize('demo/demo_data.js')/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
