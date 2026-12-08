#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — 01: load, match, QC.

Inputs (from step0_data_gate.py):
    data/raw/Dataset_EV2.xlsx   sample annotation (site, age, sex, ELISA t-tau, AD class)
    data/raw/Dataset_EV3.xlsx   proteins x samples, log10 intensities after the paper's QC
    data/raw/Dataset_EV4.xlsx   per-protein intra-/inter-assay CV

Outputs (data/processed/):
    intensity_log2_centred.csv  samples x proteins, log2, per-cohort median-centred (NaN = missing)
    meta.csv                    sample, cohort, site, label (1 = biochemical AD), kiel, age, sex, ttau_ngL
    protein_info.csv            column name, accession, gene, cv_inter, cv_intra (fractions)
outputs/qc_completeness_cv.png  QC figure

Label: EV2 "primary biochemical AD classification" (AD = t-tau > 400 ng/L and an Aβ criterion).
Per-cohort median centring is label-free and uses only each cohort's own data.

Run:  python3 01_load_qc.py
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, PROC, OUT = "data/raw", "data/processed", "outputs"
os.makedirs(PROC, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def norm_name(s):
    s = str(s).strip()
    s = re.sub(r"^\[\d+\]\s*", "", s)
    return s.split(".raw")[0].strip()


def site_to_cohort(site):
    s = str(site).lower()
    if "swed" in s:
        return "Sweden"
    if "berlin" in s:
        return "Berlin"
    if "magdeburg" in s or "kiel" in s:
        return "MagdeburgKiel"
    return None


# ---------- EV3: intensity matrix ----------
ev3 = pd.read_excel(os.path.join(RAW, "Dataset_EV3.xlsx"), sheet_name=0, header=None, engine="openpyxl")
sample_names = [norm_name(x) for x in ev3.iloc[1, 3:].tolist()]
prot = ev3.iloc[2:, :3].copy()
prot.columns = ["accession", "gene", "protein_name"]
vals = ev3.iloc[2:, 3:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
log2 = vals * np.log2(10.0)                      # log10 -> log2
print(f"EV3: {log2.shape[0]} proteins x {log2.shape[1]} samples")

# unique column names: gene symbol (first of ';' list), else accession
genes = prot["gene"].astype(str).str.split(";").str[0].replace({"nan": np.nan})
first_acc = prot["accession"].astype(str).str.split(";").str[0]
colnames, seen = [], {}
for g, a in zip(genes, first_acc):
    base = g if isinstance(g, str) and g else a
    if base in seen:
        seen[base] += 1
        base = f"{base}__{a}"
    else:
        seen[base] = 1
    colnames.append(base)
X = pd.DataFrame(log2.T, index=sample_names, columns=colnames)

# ---------- EV2: annotation ----------
ev2 = pd.read_excel(os.path.join(RAW, "Dataset_EV2.xlsx"), sheet_name=0, header=0, engine="openpyxl")
ev2.columns = [str(c).strip() for c in ev2.columns]
col = {c.lower(): c for c in ev2.columns}
def pick(key):
    for k, c in col.items():
        if key in k:
            return c
    raise KeyError(f"no EV2 column containing '{key}'; columns: {list(ev2.columns)}")

c_name, c_site = pick("sample name"), pick("collection site")
c_age, c_sex, c_ttau = pick("age"), pick("gender"), pick("t-tau")
c_cls = pick("primary biochemical")
print("EV2 sites:", ev2[c_site].value_counts(dropna=False).to_dict())
print("EV2 classes:", ev2[c_cls].value_counts(dropna=False).to_dict())

meta = pd.DataFrame({
    "sample": ev2[c_name].map(norm_name),
    "site": ev2[c_site].astype(str),
    "age": pd.to_numeric(ev2[c_age], errors="coerce"),
    "sex": ev2[c_sex].astype(str),
    "ttau_ngL": pd.to_numeric(ev2[c_ttau], errors="coerce"),
    "cls": ev2[c_cls].astype(str).str.strip().str.lower(),
})
meta["cohort"] = meta["site"].map(site_to_cohort)
meta["kiel"] = meta["site"].str.lower().str.contains("kiel").astype(int)
meta["label"] = np.where(meta["cls"].str.contains(r"\bad\b", regex=True), 1,
                         np.where(meta["cls"].str.contains("control"), 0, -1))
meta = meta.drop_duplicates("sample").set_index("sample")

common = [s for s in X.index if s in meta.index]
miss_meta = [s for s in X.index if s not in meta.index]
print(f"matched {len(common)} / {len(X)} intensity samples to annotation")
if miss_meta:
    print("  unmatched intensity samples (first 5):", miss_meta[:5])
X = X.loc[common]
meta = meta.loc[common]
drop = (meta["label"] < 0) | meta["cohort"].isna()
if drop.any():
    print(f"dropping {int(drop.sum())} samples without a usable label/cohort:",
          meta.loc[drop, ["site", "cls"]].drop_duplicates().to_dict("records"))
X, meta = X.loc[~drop], meta.loc[~drop]

print("\nn per cohort x label (1 = AD):")
print(pd.crosstab(meta["cohort"], meta["label"], margins=True))
print("Kiel samples:", int(meta["kiel"].sum()), "| their labels:", meta.loc[meta.kiel == 1, "label"].value_counts().to_dict())

# ---------- per-cohort median centring (label-free) ----------
Xc = X.copy()
for c in meta["cohort"].unique():
    idx = meta.index[meta["cohort"] == c]
    Xc.loc[idx] = X.loc[idx] - X.loc[idx].median(axis=0, skipna=True)

# ---------- EV4: per-protein CVs ----------
ev4 = pd.read_excel(os.path.join(RAW, "Dataset_EV4.xlsx"), sheet_name=0, header=None, engine="openpyxl")
hdr = [str(h).lower() for h in ev4.iloc[1].tolist()]
j_intra = [j for j, h in enumerate(hdr) if "intra-assay cv" in h]
j_inter = [j for j, h in enumerate(hdr) if "inter-assay cv" in h]
cv = pd.DataFrame({"accession": ev4.iloc[3:, 0].astype(str).values})
cv["cv_intra"] = pd.to_numeric(ev4.iloc[3:, j_intra[0]], errors="coerce").values if j_intra else np.nan
cv["cv_inter"] = pd.to_numeric(ev4.iloc[3:, j_inter[0]], errors="coerce").values if j_inter else np.nan
for c in ["cv_intra", "cv_inter"]:
    med = cv[c].median()
    if med is not None and med > 1.0:            # percent -> fraction
        cv[c] = cv[c] / 100.0
    print(f"{c}: median {cv[c].median():.3f}, n<0.20: {(cv[c] < 0.20).sum()}")

pinfo = pd.DataFrame({"col": colnames, "accession": prot["accession"].astype(str).values,
                      "gene": genes.values})
pinfo = pinfo.merge(cv, on="accession", how="left")
pinfo["completeness"] = X.notna().mean(axis=0).values
for c in meta["cohort"].unique():
    pinfo[f"compl_{c}"] = X.loc[meta.cohort == c].notna().mean(axis=0).values

Xc.to_csv(os.path.join(PROC, "intensity_log2_centred.csv"))
meta.drop(columns=["cls"]).to_csv(os.path.join(PROC, "meta.csv"))
pinfo.to_csv(os.path.join(PROC, "protein_info.csv"), index=False)
print(f"\nsaved {Xc.shape[0]} samples x {Xc.shape[1]} proteins to {PROC}/")
print("MAPT present:", "MAPT" in Xc.columns, "| comparator present:",
      {g: g in Xc.columns for g in ["ALDOA", "LDHB", "PKM"]})

# ---------- QC figure ----------
# Methods:
# 1. Proteins x samples from Dataset EV3 (log10 -> log2), matched to EV2 labels.
# 2. Left: fraction of samples with a value, per protein, separately per cohort (sorted).
# 3. Right: per-protein inter-assay CV from Dataset EV4; dashed line = 20%.
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for c in sorted(meta["cohort"].unique()):
    ax[0].plot(np.sort(pinfo[f"compl_{c}"].values)[::-1], label=c)
ax[0].axhline(0.7, ls="--", c="grey", lw=0.8)
ax[0].set_xlabel("protein (sorted)")
ax[0].set_ylabel("completeness")
ax[0].legend(frameon=False)
v = pinfo["cv_inter"].dropna().values
if len(v):
    ax[1].hist(np.clip(v, 0, 1), bins=50, color="0.4")
    ax[1].axvline(0.2, ls="--", c="grey", lw=0.8)
ax[1].set_xlabel("inter-assay CV (MS)")
ax[1].set_ylabel("proteins")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "qc_completeness_cv.png"), dpi=200)
plt.close(fig)
print("figure: outputs/qc_completeness_cv.png")
