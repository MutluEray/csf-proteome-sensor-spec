#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 03: what happens to each panel when a sensor measures it.

The model of every panel stays as trained on mass-spec data (02). Only the held-out
cohort's values are re-"measured" by a simulated sensor:
  1. value relative to the cohort median: v = 2 ** x   (x = centred log2 intensity,
     missing values set to the training imputation floor = "true" low value)
  2. multiplicative log-normal noise with only the EXCESS variance over mass spec:
        s^2 = max(0, ln(1 + CV_sensor^2) - ln(1 + CV_MS,p^2))   (CV_MS,p from Dataset EV4;
        missing -> 0, i.e. pessimistic)
  3. limit of detection f (fraction of the cohort median): v < f -> f / sqrt(2)
     (--lod-floor: v < f -> f)
  4. back to log2, the fold's training scaler, the trained coefficients, AUC.
50 noise draws per cell share the same random numbers across the grid.

Scenarios
  grid       CV in {5,10,15,20,25,30,40}% x LoD f in {0 (none), .01,.02,.05,.1,.2,.5,1,2,5}
  ms         no added noise, no LoD (mass-spec precision)
  ref20      CV 20%, reference LoD per protein (anchored: 0.5 ng/mL / typical
             concentration; others: 0.10 of the median)  -> viability rule
  ref10      CV 10%, same LoDs
  bias       ref20 + per-protein site calibration bias (log-normal, sd ln(1+b)),
             b in {0.1, 0.2, 0.3}. A constant offset per protein cannot change AUC,
             so bias is judged on balanced accuracy at a cutoff fixed on the training
             cohorts (Youden, MS precision); every scenario reports sens/spec/bacc too.
  xreact     ref20 + cross-reactivity: v_i += c * v_j, j = the protein most correlated
             with i in the training data, c in {0.01, 0.05}
Bootstrap (1,000 resamples of held-out subjects x random noise draw) for ms/ref20/ref10.

Forward selection that stopped early (02) is carried forward: the panel at k is the
largest panel <= k that the procedure returned.

Outputs (outputs/ or outputs/nokiel/):
    sweep/grid_<analysis>_<method>.csv   raw grid results per fold
    scenarios.csv                        per analysis/method/k/fold/scenario AUC (median over draws)
    summary_by_k.csv                     mean over folds, bootstrap CI, viability, required spec
    required_spec.csv                    per analysis/method/k: max CV, max LoD, tolerance area

Run:  python3 03_noise_sweep.py
      python3 03_noise_sweep.py --no-kiel
      python3 03_noise_sweep.py --lod-floor          (sensitivity: censor at f, not f/sqrt2)
"""
import os
import sys
import json
import zlib
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import load, fold_prep, fast_auc, COHORTS, TAU, K_MAX

NO_KIEL = "--no-kiel" in sys.argv
LOD_FLOOR = "--lod-floor" in sys.argv
INDIR = os.path.join("outputs", "nokiel" if NO_KIEL else "")
OUTDIR = os.path.join(INDIR, "lodfloor") if LOD_FLOOR else INDIR
SWEEP = os.path.join(OUTDIR, "sweep")
os.makedirs(SWEEP, exist_ok=True)

CVS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
LODS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00]
D = 50          # noise draws
B = 1000        # bootstrap resamples
TARGET = 0.80
FOLD_FLOOR = 0.70
REF_LOD_ABS_NGML = 0.5
REF_LOD_REL = 0.10
rng_master = np.random.default_rng(20261208)


def sensor(v, eps, cv, cv_ms, lod, bias=None):
    """v: (n,k) true relative values; eps: (D,n,k) standard normals; cv scalar; cv_ms (k,);
    lod scalar or (k,); returns log2 measured values (D,n,k)."""
    s2 = np.maximum(0.0, np.log1p(cv ** 2) - np.log1p(cv_ms ** 2))
    s = np.sqrt(s2)
    vn = v[None] * np.exp(s * eps - s2 / 2.0)
    if bias is not None:
        vn = vn * bias[:, None, :]
    lod = np.broadcast_to(np.asarray(lod, dtype=float), (v.shape[1],))
    if np.any(lod > 0):
        fill = lod if LOD_FLOOR else lod / np.sqrt(2.0)
        vn = np.where(vn < lod, fill, vn)
    return np.log2(np.maximum(vn, 1e-12))


def scores(xlog2, mu, sd, coef, b):
    return ((xlog2 - mu) / sd) @ coef + b          # (D,n)


def boot_auc(y, S, rng):
    """S: (D,n) score draws; returns (B,) AUCs with subjects resampled and a random draw each."""
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    d = rng.integers(0, S.shape[0], size=B)
    Sb = S[d[:, None], idx]
    Yb = y[idx].astype(float)
    r = rankdata(Sb, axis=1)
    n1 = Yb.sum(1)
    n0 = n - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * Yb).sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    t0 = time.time()
    X, meta, pinfo = load(no_kiel=NO_KIEL)
    with open(os.path.join(INDIR, "panels.json")) as f:
        panels = json.load(f)
    cvms_map = dict(zip(pinfo["col"], pinfo["cv_inter"].fillna(0.0)))
    specs = pd.read_csv("sensor_specs.csv")
    anchors = specs[specs.kind == "anchor"].set_index("gene")

    # carry-forward of early-stopped forward panels
    pan = {}
    for r in panels:
        pan[(r["analysis"], r["method"], r["held"], r["k"])] = r
    full = []
    keys = sorted({(r["analysis"], r["method"], r["held"]) for r in panels})
    for a, m, h in keys:
        ks = sorted(k for (a2, m2, h2, k) in pan if (a2, m2, h2) == (a, m, h))
        if m == "cmp":
            full.append((a, m, h, ks[0], pan[(a, m, h, ks[0])]))
            continue
        for k in range(1, K_MAX + 1):
            kk = max([q for q in ks if q <= k], default=None)
            if kk is not None:
                full.append((a, m, h, k, pan[(a, m, h, kk)]))

    prep_cache = {}
    rows_grid, rows_scn, boot_store = [], [], {}
    for a, m, h, k, r in full:
        if (a, h) not in prep_cache:
            cand = [c for c in X.columns if not (a == "A" and c.split("__")[0] == TAU)]
            P = fold_prep(X, meta, h, cand)
            # correlation (training data) for cross-reactivity partner
            prep_cache[(a, h)] = P
        P = prep_cache[(a, h)]
        feats = r["features"]
        coef, b0 = np.array(r["coef"]), r["intercept"]
        mu, sd = P["mu"][feats].values, P["sd"][feats].values
        x = P["Xte_raw"][feats].values
        v = 2.0 ** x
        y = P["yte"]
        cv_ms = np.array([cvms_map.get(f, 0.0) for f in feats])
        seed = zlib.crc32(f"{a}|{m}|{h}|{k}".encode())
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal((D, *v.shape))

        # reference LoD per protein (fraction of cohort median)
        tr_tau = meta.loc[P["tr"], "ttau_ngL"].median()
        ref_lod = []
        for f in feats:
            g = f.split("__")[0]
            if g in anchors.index:
                conc = tr_tau / 1000.0 if anchors.loc[g, "value"] == "data" else float(anchors.loc[g, "value"])
                ref_lod.append(REF_LOD_ABS_NGML / conc)          # both in ng/mL
            else:
                ref_lod.append(REF_LOD_REL)
        ref_lod = np.array(ref_lod)

        # --- grid (checkpointed per analysis/method below)
        for cv in CVS:
            for lod in LODS:
                xs = sensor(v, eps, cv, cv_ms, lod)
                au = fast_auc(y, scores(xs, mu, sd, coef, b0))
                rows_grid.append(dict(analysis=a, method=m, held=h, k=k, cv=cv, lod=lod,
                                      auc=float(np.nanmedian(au))))

        # --- fixed decision threshold from the TRAINING cohorts (Youden at MS precision).
        # AUC is blind to a constant per-protein calibration offset; a fixed cutoff is not.
        s_tr = P["Ztr"][feats].values @ coef + b0
        ytr = P["ytr"]
        cand_t = np.unique(s_tr)
        j = [(s_tr[ytr == 1] >= t).mean() + (s_tr[ytr == 0] < t).mean() - 1 for t in cand_t]
        thr = float(cand_t[int(np.argmax(j))])

        # --- named scenarios
        def add(name, S):
            au = fast_auc(y, S)
            sens = (S[:, y == 1] >= thr).mean(axis=1)
            spec = (S[:, y == 0] < thr).mean(axis=1)
            rows_scn.append(dict(analysis=a, method=m, held=h, k=k, scenario=name,
                                 auc=float(np.nanmedian(au)), auc_lo=float(np.nanpercentile(au, 5)),
                                 auc_hi=float(np.nanpercentile(au, 95)),
                                 sens=float(np.median(sens)), spec=float(np.median(spec)),
                                 bacc=float(np.median((sens + spec) / 2)),
                                 features=";".join(feats),
                                 ref_lod=";".join(f"{q:.3g}" for q in ref_lod)))
            return S
        S_ms = (((x - mu) / sd) @ coef + b0)[None].repeat(D, 0)
        boot_store[(a, m, h, k, "ms")] = (y, add("ms", S_ms))
        boot_store[(a, m, h, k, "ref20")] = (y, add("ref20", scores(sensor(v, eps, 0.20, cv_ms, ref_lod), mu, sd, coef, b0)))
        boot_store[(a, m, h, k, "ref10")] = (y, add("ref10", scores(sensor(v, eps, 0.10, cv_ms, ref_lod), mu, sd, coef, b0)))
        for bb in [0.1, 0.2, 0.3]:
            bias = np.exp(rng.normal(0, np.log1p(bb), size=(D, len(feats))))
            add(f"bias{int(bb*100)}", scores(sensor(v, eps, 0.20, cv_ms, ref_lod, bias=bias), mu, sd, coef, b0))
        # cross-reactivity: partner = most correlated other protein in the training data
        Xtr = P["Ztr"]
        partners = []
        for f in feats:
            c = Xtr.corrwith(Xtr[f]).drop(f).abs()
            partners.append(c.idxmax())
        vp = 2.0 ** P["Xte_raw"][partners].values
        for cc in [0.01, 0.05]:
            add(f"xreact{int(cc*100)}", scores(sensor(v + cc * vp, eps, 0.20, cv_ms, ref_lod), mu, sd, coef, b0))

    grid = pd.DataFrame(rows_grid)
    for (a, m), g in grid.groupby(["analysis", "method"]):
        g.to_csv(os.path.join(SWEEP, f"grid_{a}_{m}.csv"), index=False)
    scn = pd.DataFrame(rows_scn)
    scn.to_csv(os.path.join(OUTDIR, "scenarios.csv"), index=False)
    print(f"sweep done ({time.time()-t0:.0f}s)")

    # --- summaries over folds
    out = []
    for (a, m, k), g in scn.groupby(["analysis", "method", "k"]):
        if g["held"].nunique() < 3:
            continue
        row = dict(analysis=a, method=m, k=k)
        for name in sorted(g.scenario.unique()):
            gg = g[g.scenario == name]
            row[f"{name}_mean"] = gg.auc.mean()
            row[f"{name}_minfold"] = gg.auc.min()
            row[f"{name}_bacc_mean"] = gg.bacc.mean()
            if name in ("ms", "ref20", "ref10"):
                rb = np.random.default_rng(1)
                per_fold = [boot_auc(*boot_store[(a, m, h, k, name)], rb) for h in COHORTS
                            if (a, m, h, k, name) in boot_store]
                bm = np.nanmean(np.vstack(per_fold), axis=0)
                row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = np.nanpercentile(bm, [2.5, 97.5])
        row["viable"] = bool(row.get("ref20_mean", 0) >= TARGET and row.get("ref20_minfold", 0) >= FOLD_FLOOR)
        out.append(row)
    summ = pd.DataFrame(out)

    # --- required spec from the grid (mean over folds)
    gm = grid.groupby(["analysis", "method", "k", "cv", "lod"])["auc"].agg(["mean", "count"]).reset_index()
    gm = gm[gm["count"] == 3]
    req = []
    for (a, m, k), g in gm.groupby(["analysis", "method", "k"]):
        ok = g[g["mean"] >= TARGET]
        no_lod = ok[ok.lod == 0.0]
        best_cv = ok[ok.cv == min(CVS)]
        req.append(dict(analysis=a, method=m, k=k,
                        max_cv_no_lod=no_lod.cv.max() if len(no_lod) else np.nan,
                        max_lod_at_cv5=best_cv[best_cv.lod > 0].lod.max() if len(best_cv[best_cv.lod > 0]) else (0.0 if len(best_cv) else np.nan),
                        tolerance_area=len(ok) / (len(CVS) * len(LODS))))
    req = pd.DataFrame(req)
    summ = summ.merge(req, on=["analysis", "method", "k"], how="left")
    summ.to_csv(os.path.join(OUTDIR, "summary_by_k.csv"), index=False)
    req.to_csv(os.path.join(OUTDIR, "required_spec.csv"), index=False)

    pd.set_option("display.width", 200)
    cols = ["analysis", "method", "k", "ms_mean", "ms_ci_lo", "ms_ci_hi", "ref20_mean", "ref20_minfold",
            "ref20_ci_lo", "ref20_ci_hi", "viable", "max_cv_no_lod", "max_lod_at_cv5", "tolerance_area"]
    cols_b = ["analysis", "method", "k", "ms_bacc_mean", "ref20_bacc_mean", "bias10_bacc_mean",
              "bias20_bacc_mean", "bias30_bacc_mean"]
    print(summ[[c for c in cols if c in summ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nBalanced accuracy at the training-cohort cutoff (mean over 3 held-out cohorts):")
    print(summ[[c for c in cols_b if c in summ]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    a_only = req[(req.analysis == "A") & (req.method != "cmp")].sort_values(["tolerance_area", "k"], ascending=[False, True])
    if len(a_only):
        top = a_only.iloc[0]
        print(f"\nMost noise-tolerant (analysis A): method={top.method}, k={int(top.k)}, "
              f"tolerance area={top.tolerance_area:.2f}")
    print(f"\nviable panels (A): {summ[(summ.analysis=='A') & summ.viable][['method','k']].values.tolist()}")
    print(f"saved to {OUTDIR}/ ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
