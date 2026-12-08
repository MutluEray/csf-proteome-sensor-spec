#!/usr/bin/env python3
"""
N4 / csf-proteome-sensor-spec — Step 0 data gate.

Downloads the Bader et al. 2020 (Mol Syst Biol, doi 10.15252/msb.20199356)
supporting information and checks whether it holds a PER-SAMPLE protein
intensity matrix with cohort and AD / non-AD labels.

It does NOT analyse anything. It prints and saves a structural report
(sheets, shapes, headers, label-like rows/columns, missingness) that you paste
back into the chat; the loader for step 2 is written from that report.

Run (from the project folder):
    python3 step0_data_gate.py

Outputs:
    data/raw/                  downloaded files (~41 MB total expected)
    outputs/step0_report.txt   the report to paste back
    outputs/step0_sheets.csv   one row per sheet (file, sheet, shape, numeric cols, ...)

Needs: pandas + openpyxl (both in a standard Anaconda base env).
"""

import os
import re
import sys
import json
import time
import urllib.request
import urllib.error

import pandas as pd

BASE = ("https://static-content.springer.com/esm/"
        "art%3A10.15252%2Fmsb.20199356/MediaObjects/")
FILES = {
    "Appendix.pdf":         "44320_2020_BFMSB199356_MOESM1_ESM.pdf",
    "ExpandedViewFigs.pdf": "44320_2020_BFMSB199356_MOESM2_ESM.pdf",
    "Dataset_EV1.xlsx":     "44320_2020_BFMSB199356_MOESM3_ESM.xlsx",
    "Dataset_EV2.xlsx":     "44320_2020_BFMSB199356_MOESM4_ESM.xlsx",
    "Dataset_EV3.xlsx":     "44320_2020_BFMSB199356_MOESM5_ESM.xlsx",
    "Dataset_EV4.xlsx":     "44320_2020_BFMSB199356_MOESM6_ESM.xlsx",
    "Dataset_EV5.xlsx":     "44320_2020_BFMSB199356_MOESM7_ESM.xlsx",
    "Dataset_EV6.xlsx":     "44320_2020_BFMSB199356_MOESM8_ESM.xlsx",
    "Dataset_EV7.xlsx":     "44320_2020_BFMSB199356_MOESM9_ESM.xlsx",
}
PRIDE_FILES_API = ("https://www.ebi.ac.uk/pride/ws/archive/v2/files/byProject"
                   "?accession=PXD016278&pageSize=500")

RAW = os.path.join("data", "raw")
OUT = "outputs"
os.makedirs(RAW, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

LABEL_PATTERNS = [
    r"\bnon[- ‐]?AD\b", r"\bAD\b", r"sweden", r"magdeburg", r"kiel", r"berlin",
    r"cohort", r"study", r"diagnos", r"\bt[- ‐]?tau\b", r"p[- ‐]?tau", r"a[βb]",
    r"amyloid", r"\bage\b", r"\bsex\b", r"gender", r"mmse", r"control",
    r"sample", r"patient", r"subject", r"\bCV\b",
]
PROTEIN_ID_PAT = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}")

report_lines = []


def log(s=""):
    print(s)
    report_lines.append(str(s))


def download(name, remote):
    dest = os.path.join(RAW, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        log(f"  have  {name} ({os.path.getsize(dest)/1e6:.1f} MB)")
        return dest
    url = BASE + remote
    req = urllib.request.Request(url, headers={"User-Agent": "csf-proteome-sensor-spec/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            log(f"  got   {name} ({os.path.getsize(dest)/1e6:.1f} MB)")
            return dest
        except (urllib.error.URLError, TimeoutError) as e:
            log(f"  retry {name}: {e}")
            time.sleep(3)
    log(f"  FAILED {name}. Download it in a browser from:\n    {url}\n  and save as {dest}")
    return None


def is_num(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def label_hits(df, max_hits=25):
    """Find cells in the first 15 rows / first 15 columns that look like labels."""
    hits = []
    nr, nc = df.shape
    zones = [(range(min(15, nr)), range(nc)), (range(nr), range(min(15, nc)))]
    seen = set()
    for rows, cols in zones:
        for i in rows:
            for j in cols:
                v = df.iat[i, j]
                if not isinstance(v, str) or (i, j) in seen:
                    continue
                for p in LABEL_PATTERNS:
                    if re.search(p, v, flags=re.I):
                        hits.append((i, j, v[:60]))
                        seen.add((i, j))
                        break
                if len(hits) >= max_hits:
                    return hits
    return hits


def inspect_sheet(fname, sheet, df):
    nr, nc = df.shape
    num_mask = df.map(is_num) if hasattr(df, "map") else df.applymap(is_num)
    num_cols = int((num_mask.mean(axis=0) > 0.5).sum())
    num_rows = int((num_mask.mean(axis=1) > 0.5).sum())
    # protein-ID-like cells in the first 3 columns / first 3 rows
    pid_col = max(int(df.iloc[:, j].astype(str).str.match(PROTEIN_ID_PAT).sum()) for j in range(min(3, nc))) if nc else 0
    pid_row = max(int(df.iloc[i, :].astype(str).str.match(PROTEIN_ID_PAT).sum()) for i in range(min(3, nr))) if nr else 0
    # missingness over the numeric block
    block = df.loc[num_mask.mean(axis=1) > 0.5, num_mask.mean(axis=0) > 0.5]
    miss = float(block.isna().mean().mean()) if block.size else float("nan")

    log(f"\n--- {fname} :: sheet '{sheet}'  shape {nr} x {nc}")
    log(f"    mostly-numeric columns: {num_cols} | mostly-numeric rows: {num_rows}")
    log(f"    UniProt-like IDs: down a column {pid_col}, across a row {pid_row}")
    log(f"    missing fraction in numeric block: {miss:.3f}")
    preview = df.iloc[:6, :10].astype(str).map(lambda s: s[:18]) if hasattr(df, "map") else df.iloc[:6, :10].astype(str).applymap(lambda s: s[:18])
    log("    top-left 6x10 cells:")
    for _, row in preview.iterrows():
        log("      | " + " | ".join(row.tolist()))
    if nc > 10:
        log("    last 4 header cells of row 0-2:")
        for i in range(min(3, nr)):
            log("      row %d: %s" % (i, [str(x)[:25] for x in df.iloc[i, -4:].tolist()]))
    hits = label_hits(df)
    if hits:
        log("    label-like cells (row, col, text):")
        for h in hits:
            log(f"      {h}")

    candidate = (num_cols >= 50 and num_rows >= 300) or (num_rows >= 50 and num_cols >= 300)
    if candidate:
        log("    >>> CANDIDATE per-sample matrix")
        # count values of label-like rows across columns (e.g. cohort / AD rows)
        for i in range(min(15, nr)):
            vals = df.iloc[i, :].dropna().astype(str)
            vals = vals[~vals.map(is_num)]
            if 1 < vals.nunique() <= 12 and len(vals) >= 50:
                log(f"      row {i} levels: {vals.value_counts().to_dict()}")
        for j in range(min(15, nc)):
            vals = df.iloc[:, j].dropna().astype(str)
            vals = vals[~vals.map(is_num)]
            if 1 < vals.nunique() <= 12 and len(vals) >= 50:
                log(f"      col {j} levels: {vals.value_counts().to_dict()}")

    return dict(file=fname, sheet=sheet, n_rows=nr, n_cols=nc, numeric_cols=num_cols,
                numeric_rows=num_rows, uniprot_down_col=pid_col, uniprot_across_row=pid_row,
                missing_frac=round(miss, 4) if miss == miss else None, candidate=candidate)


def pride_listing():
    """Fallback only: list processed (non-RAW) files in PXD016278. No downloads."""
    log("\n=== PRIDE PXD016278 file listing (non-RAW files only; fallback check) ===")
    try:
        req = urllib.request.Request(PRIDE_FILES_API, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            files = json.load(r)
    except Exception as e:
        log(f"  could not list PRIDE files: {e}")
        return
    cats = {}
    for f in files:
        c = (f.get("fileCategory") or {}).get("value", "?")
        cats[c] = cats.get(c, 0) + 1
    log(f"  {len(files)} files; categories: {cats}")
    for f in files:
        c = (f.get("fileCategory") or {}).get("value", "?")
        if c != "RAW":
            log(f"  {c:10s} {f.get('fileName')}  {int(f.get('fileSizeBytes', 0))/1e6:.1f} MB")


def main():
    log("N4 step 0 — Bader et al. 2020 supporting information")
    log("=" * 60)
    paths = {}
    for name, remote in FILES.items():
        paths[name] = download(name, remote)

    rows = []
    for name, p in paths.items():
        if not p or not name.endswith(".xlsx"):
            continue
        try:
            sheets = pd.read_excel(p, sheet_name=None, header=None, engine="openpyxl")
        except Exception as e:
            log(f"\n!!! could not read {name}: {e}")
            continue
        log(f"\n===== {name}: {len(sheets)} sheet(s): {list(sheets)}")
        for sh, df in sheets.items():
            rows.append(inspect_sheet(name, sh, df))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "step0_sheets.csv"), index=False)

    n_cand = sum(r["candidate"] for r in rows)
    log("\n=== SUMMARY ===")
    log(f"sheets inspected: {len(rows)}; candidate per-sample matrices: {n_cand}")
    if n_cand == 0:
        log("No per-sample matrix found in the supplement -> checking PRIDE for processed files.")
        pride_listing()
    else:
        log("Per-sample candidate(s) found. Paste this whole report back into the chat.")

    with open(os.path.join(OUT, "step0_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
    print(f"\nReport written to {os.path.join(OUT, 'step0_report.txt')}")


if __name__ == "__main__":
    sys.exit(main())
