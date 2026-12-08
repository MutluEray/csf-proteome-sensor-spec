# csf-proteome-sensor-spec

**What must a point-of-care sensor achieve for a small CSF Alzheimer panel?**

Protein panels for Alzheimer's disease are usually found with mass spectrometry and then reported at mass-spec precision. This repo asks the device question instead. If each protein in a small CSF panel were measured by a point-of-care sensor, with its own limit of detection (LoD), CV, site calibration bias and cross-reactivity, would the panel still work in a cohort it has never seen?

## Data
Bader et al. 2020, *Proteome profiling in cerebrospinal fluid reveals novel biomarkers of Alzheimer's disease*, Mol Syst Biol 16:e9356 ([doi](https://doi.org/10.15252/msb.20199356)); supporting Datasets EV2–EV4.
- 1,484 proteins × 197 CSF samples from three cohorts (Sweden, Magdeburg/Kiel, Berlin).
- Labels: the paper's biochemical AD classification.
- Nothing is redistributed here; `step0_data_gate.py` downloads the files from the publisher.

## Method
1. **Leave-one-cohort-out.** Every filter, imputation floor, scaler and panel is learned on two cohorts and tested on the third.
2. **Panels of k = 1–10 proteins:**
   - L1-logistic path;
   - greedy forward selection with early stopping;
   - the published ALDOA + LDHB + PKM panel (van Zalm et al. 2023) as comparator.
3. **Two analyses:** A excludes tau (MAPT), because the AD label is defined with ELISA tau; B keeps all proteins.
4. **Simulated sensor**, applied only to the held-out cohort:
   - log-normal CV noise in excess of each protein's mass-spec CV;
   - an LoD floor;
   - per-protein site calibration bias;
   - cross-reactivity.
   Outputs: AUC over a CV × LoD grid, plus balanced accuracy at a cutoff fixed on the training cohorts.

## Main results
- **Tau-free panels just pass.** L1 panels with 7–10 proteins keep mean held-out AUC ≥ 0.80 with a 20%-CV sensor (k = 7: 0.816, 95% CI 0.748–0.876).
- **Sensor precision is not the bottleneck.** Going from mass spec to 20% CV costs ~0.01–0.03 AUC. Moving a fixed cutoff to a new site turns AUC ~0.83 into ~0.71–0.74 balanced accuracy, and 30% calibration bias costs a further 0.02–0.04.
- **Detection limit.** Markers that rise in AD tolerate an LoD up to about their median concentration. Tau does not: at a lateral-flow-class LoD (0.5 ng/mL), tau alone falls from AUC 0.89 to 0.69 in the Sweden fold.
- **Panel composition is unstable.** Which proteins are chosen changes between folds and when the young Kiel controls are removed. ALDOA, SPP1 and 14-3-3 proteins recur.

## Limitations
- Three small cohorts (~200 people); CSF, not blood; diagnostic, not prognostic.
- Relative intensities; absolute anchors only for tau and DJ-1.
- Sensor noise is simulated from literature ranges.
- Held-out cohorts are median-centred on themselves, which makes cutoff transfer optimistic.

## Run
```
python3 step0_data_gate.py      # download + structure report
python3 01_load_qc.py           # matrix, labels, QC
python3 02_panel_selection.py   # leave-one-cohort-out panels
python3 03_noise_sweep.py       # sensor simulation
python3 04_figures.py           # figures + selection frequency
python3 05_page_figures.py      # explanatory figures for the project page
python3 06_export_demo.py       # data for demo/sensor_spec_explorer.html
# sensitivity: add --no-kiel to 02, 03 and 04; add --lod-floor to 03 and 04
```
Needs numpy, pandas, scipy, scikit-learn, matplotlib and openpyxl. Runs in about a minute on a laptop.

Interactive explorer: open `demo/sensor_spec_explorer.html` after running 06. Live version: https://mutlueray.github.io/projects/csf-sensor-spec.html

Files: `common.py` (shared helpers), `sensor_specs.csv` (absolute anchors and sensor reference values, each with its source).
