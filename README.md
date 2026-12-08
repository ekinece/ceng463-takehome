# CENG 463 Machine Learning: Take-Home Midterm

A full machine-learning study on two public UCI datasets:

| Questions | Dataset | Task |
|---|---|---|
| Q1, Q2, Q4, Q5 | **Myocardial Infarction Complications** (UCI #579; Golovenkin et al., 2020) | Predict in-hospital death (`LET_IS > 0`, 15.9 %) **at the time of admission**, using only the 102 admission-time inputs |
| Q3 | **Infrared Thermography Temperature** (UCI #925; Wang et al., 2022) | Predict oral temperature (°C, monitor mode) from facial infrared readings |

The report is `report/main.pdf` (LaTeX source `report/main.tex`). `PLAN.md` explains why these datasets were chosen.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python run_all.py               # ~6.5 min on a 20-thread laptop CPU
```

`run_all.py` runs the scripts in protocol order:

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 0 | `src/fetch_data.py` | downloads both datasets via `ucimlrepo` | `data/raw/*/*.csv` |
| 1 | `src/q1_data_prep.py` | creates the **frozen splits** (seed 463), audit, stratification study, representations, leakage demo | `results/splits_*.json`, `results/tables/q1_*`, `results/figures/q1_*` |
| 2 | `src/q2_classification.py` | Dummy / Logistic Regression / Gaussian NB / Bernoulli NB / k-NN, imbalance strategies, error analysis | `q2_*`, `results/models/q2_*.joblib` |
| 3 | `src/q3_regression.py` | Dummy / OLS / Ridge / Lasso / tree / random forest, complexity curves, regularisation paths, residuals | `q3_*` |
| 4 | `src/q4_trees.py` | Decision tree, random forest, AdaBoost, gradient boosting, tree correlation, importance checks | `q4_*`, `results/models/q4_*.joblib` |
| 4b | `src/check_dt_ties.py` | explains the decision tree's 0.690 (Q4, `predict()`) vs 0.698 (Q5, `p >= 0.5`) validation Macro-F1: 5 validation patients sit in leaves with p = 0.5 exactly | `results/dt_tie_check.json` |
| 5 | `src/q5_selection.py` | repeated CV, robustness, paired bootstrap, MCDA, **freeze**, then the single test evaluation | `q5_*`, `results/frozen_config.json`, `q3_final_test` |

Compile the report (portable [Tectonic](https://tectonic-typesetting.github.io), no TeX install needed):

```bash
cd report && ..\tools\tectonic.exe main.tex
```

## Protocol guarantees (enforced in the code)

* Splits are made once, before anything is fitted, and stored in `results/splits_*.json`.
* All imputation, encoding, scaling, discretisation, feature selection and oversampling happen inside `sklearn` pipelines, so they are refit inside each CV training fold.
* `load_mi()` / `load_irt()` only return the test partition when called with `include_test=True`. Only `final_test()` in `q5_selection.py` does that, and it runs after `frozen_config.json` (model hashes, threshold, selection rule) has been written. The hashes are checked before scoring.
* The invalid procedures in the Q1 leakage demo only use train and validation rows. They are labelled `INVALID` everywhere.

## Layout

```
data/raw/            downloaded CSVs (not modified)
src/                 all code; common.py holds shared loaders, pipelines, metrics
results/tables/      every table as .csv and as a LaTeX .tex fragment
results/figures/     every figure as .pdf (report) and .png (preview)
results/models/      fitted, frozen models (joblib)
results/env.json     hardware / software summary
report/              main.tex, protocol_diagram.tex, compiled main.pdf
```
