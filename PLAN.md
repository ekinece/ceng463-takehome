# CENG 463 Take-Home — Project Plan

## Dataset choices (deliberately non-obvious)

| Use | Dataset | Why it fits | Why it is not the "default" answer |
|---|---|---|---|
| Q1, Q2, Q4, Q5 (classification) | **Myocardial Infarction Complications** (UCI #579, Golovenkin et al. 2020, Krasnoyarsk). 1,700 patients, 111 inputs, 12 outcome columns. | Mixed binary / ordinal-categorical / continuous predictors, heavy and *informative* missingness (0.2%–99.8%), imbalanced target (in-hospital death 15.9%), manageable size. | Not Titanic / Adult / Breast-Cancer / Heart / Telco. It also has two built-in leakage traps from the real world: (1) **temporal leakage** — day-2/day-3 hospital columns are missing for 45% of patients who died vs 0.3% of survivors, because those patients did not live to day 3; (2) **outcome leakage** — sibling outcome columns such as `RAZRIV` (myocardial rupture) imply death with probability 1. |
| Q3 (regression) | **Infrared Thermography Temperature** (UCI #925, Wang et al. 2021/2023). 1,020 subjects, 33 inputs, target = oral temperature (°C, monitor mode). | Continuous target in physical units, ~25 thermal features with near-collinearity (|r| > 0.95), categorical demographics, missing values, real anomalies (Distance = 79 m, overlapping age bins), fever outliers in the target tail. | Not California housing / Boston / Ames / insurance. A second target column (`aveOralF`, fast-mode oral reading of the same subject) is a ready-made leakage hazard that must be excluded. |

**Prediction task (classification):** predict in-hospital death (`LET_IS > 0`) **at the time of admission**, using only the columns the dataset authors allow at that time (2–112 excluding 93–105).

**Fixed seed:** `463` everywhere. **Split:** stratified 60/20/20 → train 1020 / validation 340 / test 340 (classification); quantile-stratified 60/20/20 → 612 / 204 / 204 (regression).

## Milestones

| # | Milestone | Deliverables |
|---|---|---|
| M0 | Environment, data download, project skeleton | `src/fetch_data.py`, `requirements.txt`, `results/env.txt` |
| M1 | **Q1** audit, split study, leakage-safe pipeline, 3 controlled leakage demos, protocol diagram | audit table, stratification deviation table/plot, leakage table, protocol figure |
| M2 | **Q2** Dummy / LR / NB (2 representations) / k-NN tuned by 5-fold CV on train; metrics on validation; imbalance interventions; ≥10 error cases | tuning tables, metric tables, confusion matrices, ROC/PR curves, error table |
| M3 | **Q3** regression audit, Dummy/OLS/Ridge/Lasso/Tree/RF, complexity curves, regularisation paths, residual study | metrics table, curves, coefficient paths, residual plots, top-residual table |
| M4 | **Q4** DT (gini vs entropy vs log-loss), RF, AdaBoost, GB; tree-correlation measurement; staged boosting curves; timing; impurity vs permutation importance (+ random-noise probe) | tree figure + 3 decision paths, ensemble curves, importance tables |
| M5 | **Q5** repeated-CV comparison, missing-feature robustness study, paired bootstrap CI, multi-criteria table + weight sensitivity, **single** final test evaluation | CV table, robustness plot, bootstrap table, MCDA table, final test table |
| M6 | LaTeX report (9 required sections) compiled to PDF, README with reproduction steps, archive | `report/main.tex`, `report/main.pdf`, `submission.zip` |

## Protocol rules enforced in code
* Splits are created once (`results/splits.json`) before any fitting; every later script reads them.
* All imputation / scaling / encoding / discretisation / resampling lives inside `sklearn` pipelines, so it is refit inside each CV training fold.
* Hyperparameters are chosen by 5-fold stratified CV on the training set (selection metric: Macro-F1). The validation set is used for model comparison, threshold/imbalance analysis, error analysis, robustness and bootstrap.
* The test set is touched by exactly one script (`q5_selection.py`, final section) after all hyperparameters and the selection rule are frozen in `results/frozen_config.json`.
