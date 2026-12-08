"""Shared helpers for csf-proteome-sensor-spec (imported by 02, 03, 04)."""
import os
import numpy as np
import pandas as pd

PROC, OUT = "data/processed", "outputs"
COHORTS = ["Sweden", "MagdeburgKiel", "Berlin"]
COMPARATOR = ["ALDOA", "LDHB", "PKM"]      # van Zalm et al. 2023 3-enzyme panel
TAU = "MAPT"
K_MAX = 10
MIN_COMPLETENESS = 0.70                   # per training cohort
IMPUTE_Q = 0.01                           # training 1st percentile


def load(no_kiel=False):
    X = pd.read_csv(os.path.join(PROC, "intensity_log2_centred.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(PROC, "meta.csv"), index_col=0)
    pinfo = pd.read_csv(os.path.join(PROC, "protein_info.csv"))
    if no_kiel:
        keep = meta["kiel"] == 0
        X, meta = X.loc[keep], meta.loc[keep]
    return X, meta, pinfo


def fast_auc(y, s):
    """AUC via ranks. y: (n,), s: (..., n). Ties get average rank."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.full(s.shape[:-1], np.nan)
    from scipy.stats import rankdata
    ranks = rankdata(s, axis=-1)          # average ranks for ties
    r1 = ranks[..., y].sum(axis=-1)
    return (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def fold_prep(X, meta, held, candidates):
    """Training-only filter, imputation floors and scaler for one leave-one-cohort-out fold."""
    tr = meta.index[meta.cohort != held]
    te = meta.index[meta.cohort == held]
    tr_coh = [c for c in meta.cohort.unique() if c != held]
    ok = [p for p in candidates
          if all(X.loc[meta.index[meta.cohort == c], p].notna().mean() >= MIN_COMPLETENESS for c in tr_coh)]
    floors = X.loc[tr, ok].quantile(IMPUTE_Q)
    Xtr = X.loc[tr, ok].fillna(floors)
    Xte = X.loc[te, ok].fillna(floors)
    mu, sd = Xtr.mean(), Xtr.std(ddof=0).replace(0, 1.0)
    return dict(tr=tr, te=te, tr_coh=tr_coh, feats=ok, floors=floors, mu=mu, sd=sd,
                Ztr=(Xtr - mu) / sd, Zte=(Xte - mu) / sd, Xte_raw=Xte,
                ytr=meta.loc[tr, "label"].values, yte=meta.loc[te, "label"].values,
                cohort_tr=meta.loc[tr, "cohort"].values)
