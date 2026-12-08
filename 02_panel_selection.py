#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 02: leave-one-cohort-out panel selection, k = 1..10.

Analyses:  A = MAPT excluded (primary; the AD label is built from ELISA tau)
           B = all proteins (reference; partly circular)
Methods:   l1   = order of entry along an L1-logistic path (training cohorts only)
           fwd  = greedy forward selection scored by inner leave-one-cohort-out AUC
                  between the two training cohorts; early stopping:
                  success (inner AUC >= 0.95), stall (gain < 0.005 for 2 steps),
                  stuck at chance (inner AUC < 0.55 after 3 proteins)
           cmp  = fixed comparator panel ALDOA + LDHB + PKM (van Zalm et al. 2023), refit per fold
Every fold: completeness filter, imputation floor (training 1st percentile) and scaler
come from the two training cohorts only. Final model per k: L2 logistic (C = 1).

Outputs (outputs/ or outputs/nokiel/):
    panels.json            every fitted panel (features, coefficients, held-out AUC)
    auc_ms_precision.csv   held-out AUC at mass-spec precision per analysis/method/fold/k

Run:  python3 02_panel_selection.py            (all samples)
      python3 02_panel_selection.py --no-kiel  (sensitivity: Kiel young controls removed)
"""
import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import load, fold_prep, fast_auc, COHORTS, COMPARATOR, TAU, K_MAX

warnings.filterwarnings("ignore")
NO_KIEL = "--no-kiel" in sys.argv
OUTDIR = os.path.join("outputs", "nokiel" if NO_KIEL else "")
os.makedirs(OUTDIR, exist_ok=True)
N_PRESCREEN = 300
C_FINAL = 1.0


def fit(Z, y):
    m = LogisticRegression(C=C_FINAL, max_iter=2000)
    m.fit(Z, y)
    return m


def inner_auc(P, feats):
    """Mean AUC of train-on-one / test-on-other between the two training cohorts."""
    Z, y, coh = P["Ztr"][feats].values, P["ytr"], P["cohort_tr"]
    a, b = P["tr_coh"]
    out = []
    for c1, c2 in [(a, b), (b, a)]:
        i1, i2 = coh == c1, coh == c2
        if len(np.unique(y[i1])) < 2 or len(np.unique(y[i2])) < 2:
            continue
        m = fit(Z[i1], y[i1])
        out.append(fast_auc(y[i2], m.decision_function(Z[i2])))
    return float(np.mean(out)) if out else np.nan


def l1_order(P):
    Z, y = P["Ztr"].values, P["ytr"]
    order = []
    for C in np.logspace(-3, 1, 80):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000).fit(Z, y)
        nz = np.flatnonzero(m.coef_[0])
        new = [j for j in nz if j not in order]
        new.sort(key=lambda j: -abs(m.coef_[0][j]))
        order += new
        if len(order) >= K_MAX:
            break
    return [P["feats"][j] for j in order[:K_MAX]]


def forward(P):
    y = P["ytr"]
    uni = {f: abs(fast_auc(y, P["Ztr"][f].values) - 0.5) for f in P["feats"]}
    pool = sorted(uni, key=uni.get, reverse=True)[:N_PRESCREEN]
    chosen, scores, stall, reason = [], [], 0, "k_max"
    for step in range(K_MAX):
        best, best_s = None, -np.inf
        for f in pool:
            if f in chosen:
                continue
            s = inner_auc(P, chosen + [f])
            if s > best_s:
                best, best_s = f, s
        chosen.append(best)
        scores.append(best_s)
        if best_s >= 0.95:
            reason = "success"
            break
        if len(scores) >= 2 and scores[-1] - scores[-2] < 0.005:
            stall += 1
            if stall >= 2:
                reason = "stall"
                break
        else:
            stall = 0
        if len(chosen) >= 3 and best_s < 0.55:
            reason = "stuck_at_chance"
            break
    return chosen, scores, reason


def evaluate(P, feats):
    m = fit(P["Ztr"][feats].values, P["ytr"])
    auc = fast_auc(P["yte"], m.decision_function(P["Zte"][feats].values))
    return m, float(auc)


def main():
    X, meta, pinfo = load(no_kiel=NO_KIEL)
    print(f"{'NO-KIEL ' if NO_KIEL else ''}data: {X.shape[0]} samples x {X.shape[1]} proteins")
    records = []
    t0 = time.time()
    for analysis in ["A", "B"]:
        cand = [c for c in X.columns if not (analysis == "A" and c.split("__")[0] == TAU)]
        for held in COHORTS:
            if held not in set(meta.cohort):
                continue
            P = fold_prep(X, meta, held, cand)
            print(f"[{analysis}] held-out {held}: {len(P['te'])} test, {len(P['feats'])} candidates "
                  f"after completeness filter ({time.time()-t0:.0f}s)")

            panels = {"l1": (l1_order(P), None, "path")}
            fw, sc, why = forward(P)
            panels["fwd"] = (fw, sc, why)
            for method, (order, scores, why) in panels.items():
                for k in range(1, len(order) + 1):
                    feats = order[:k]
                    m, auc = evaluate(P, feats)
                    records.append(dict(analysis=analysis, method=method, held=held, k=k,
                                        features=feats, coef=m.coef_[0].tolist(),
                                        intercept=float(m.intercept_[0]), auc_ms=auc,
                                        inner_auc=None if scores is None else scores[k-1],
                                        stop=why))
                print(f"   {method}: k=1..{len(order)}  held-out AUC "
                      + " ".join(f"{r['auc_ms']:.2f}" for r in records
                                 if r['analysis'] == analysis and r['method'] == method and r['held'] == held)
                      + f"  (stop: {why})")
            cmp_feats = [g for g in COMPARATOR if g in P["feats"]]
            if cmp_feats:
                m, auc = evaluate(P, cmp_feats)
                records.append(dict(analysis=analysis, method="cmp", held=held, k=len(cmp_feats),
                                    features=cmp_feats, coef=m.coef_[0].tolist(),
                                    intercept=float(m.intercept_[0]), auc_ms=auc,
                                    inner_auc=None, stop="fixed"))
                print(f"   cmp {cmp_feats}: held-out AUC {auc:.2f}")
            else:
                print("   cmp: comparator proteins did not pass the completeness filter")

    with open(os.path.join(OUTDIR, "panels.json"), "w") as f:
        json.dump(records, f, indent=1)
    df = pd.DataFrame(records).drop(columns=["coef"])
    df["features"] = df["features"].map(lambda v: ";".join(v))
    df.to_csv(os.path.join(OUTDIR, "auc_ms_precision.csv"), index=False)

    summ = (df.groupby(["analysis", "method", "k"])["auc_ms"]
              .agg(["mean", "min", "count"]).reset_index())
    print("\nMean held-out AUC over folds at mass-spec precision (count = folds reaching that k):")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsaved {OUTDIR}/panels.json and auc_ms_precision.csv ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
