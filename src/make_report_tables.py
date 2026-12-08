"""Build compact, report-ready LaTeX tables from results/tables/*.csv.

Every number in the report's tables comes from here (no manual copying).
Output: report/tables/*.tex
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("~", r"$\sim$"), ("^", r"\^{}"), (">=", r"$\geq$"), ("<=", r"$\leq$")]:
        s = s.replace(a, b)
    return s


def tex(df, name, fmt=None, align=None, size=r"\footnotesize", raw_cols=()):
    fmt = fmt or {}
    cols = list(df.columns)
    if align is None:
        align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    L = [size, r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in raw_cols:
                cells.append(str(v))
            elif isinstance(v, (float, np.floating)):
                cells.append("--" if np.isnan(v) else (fmt.get(c, "{:.3f}").format(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(fmt.get(c, "{:d}").format(v))
            else:
                cells.append(esc(v))
        L.append(" & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(L), encoding="utf-8")


def pm(m, s, f="{:.3f}"):
    return f"{f.format(m)} $\\pm$ {f.format(s)}"


def params(s):
    s = s.replace("np.float64(", "").replace(")", "")
    try:
        d = ast.literal_eval(s)
    except Exception:
        return esc(s)
    out = []
    for k, v in d.items():
        k = k.replace("clf__", "").replace("pre__cont__kb__", "").replace("reg__", "")
        if isinstance(v, float):
            v = f"{v:.3g}"
        out.append(f"{k}={v}")
    return esc(", ".join(out))


# ------------------------------- Q1 -------------------------------
a = pd.read_csv(T / "q1_audit_summary.csv")
L = [r"\footnotesize", r"\begin{tabular}{P{0.24\linewidth}P{0.7\linewidth}}", r"\toprule", r"Aspect & Finding \\", r"\midrule"]
# plain-English wording for the indicator notation used in the CSV
a["Finding"] = (a["Finding"].str.replace("GIPO_K = 1[K<4]", "GIPO_K is 1 when K_BLOOD < 4", regex=False)
                .str.replace("GIPER_NA = 1[Na>150]", "GIPER_NA is 1 when NA_BLOOD > 150", regex=False))
L += [f"{esc(r.Aspect)} & {esc(r.Finding)} \\\\" for r in a.itertuples()]
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "q1_audit.tex").write_text("\n".join(L), encoding="utf-8")

s = pd.read_csv(T / "q1_split_sizes.csv")
s.columns = ["Partition", "n", "Died", "Death rate"]
tex(s, "q1_split_sizes", fmt={"Death rate": "{:.4f}"})

s = pd.read_csv(T / "q1_strat_vs_random.csv")
s = s.rename(columns={"sampling": "Sampling", "mean_abs_dev_pp": "Mean dev. (pp)", "p95_dev_pp": "95th pct (pp)",
                      "max_dev_pp": "Max (pp)", "p_dev_gt_3pp": "P(dev > 3 pp)", "cv_fold_p95_dev_pp": "CV-fold 95th (pp)",
                      "p_rare_cause_absent": "P(cause 5 absent)"})
s["Sampling"] = s.Sampling.str.replace("_", " ")
tex(s, "q1_strat", fmt={c: "{:.2f}" for c in s.columns[1:]})

s = pd.read_csv(T / "q1_representations.csv")[["representation", "used_by", "n_features_out"]]
s.columns = ["Representation", "Used by", "Features after transform"]
tex(s, "q1_repr")

s = pd.read_csv(T / "q1_leakage.csv")
s["Procedure"] = s.procedure
s["CV ROC-AUC"] = [pm(m, d) for m, d in zip(s.cv_roc_auc, s.cv_roc_auc_sd)]
s["CV PR-AUC"] = [pm(m, d) for m, d in zip(s.cv_pr_auc, s.cv_pr_auc_sd)]
s["CV Macro-F1"] = [pm(m, d) for m, d in zip(s.cv_macro_f1, s.cv_macro_f1_sd)]
s = s[["Procedure", "validity", "CV ROC-AUC", "CV PR-AUC", "CV Macro-F1", "val_roc_auc", "val_pr_auc", "val_macro_f1"]]
s.columns = ["Procedure", "Status", "CV ROC-AUC", "CV PR-AUC", "CV Macro-F1", "Val AUC", "Val PR-AUC", "Val F1"]
s["Procedure"] = s.Procedure.str.replace(" (admission inputs)", "")
tex(s, "q1_leakage", size=r"\scriptsize", raw_cols=("CV ROC-AUC", "CV PR-AUC", "CV Macro-F1"), align="P{0.30\\linewidth}lccc rrr")

# ------------------------------- Q2 -------------------------------
s = pd.read_csv(T / "q2_tuning.csv")
s["Best hyperparameters"] = s.best_params.map(params)
s["CV Macro-F1"] = [pm(m, d) for m, d in zip(s.cv_macro_f1, s.cv_macro_f1_sd)]
s = s[["model", "imbalance", "n_configs", "Best hyperparameters", "CV Macro-F1", "cv_roc_auc", "cv_pr_auc", "cv_recall_died"]]
s.columns = ["Model", "Imbalance strategy", "Configs", "Best hyperparameters", "CV Macro-F1", "CV AUC", "CV PR-AUC", "CV recall(died)"]
s["Imbalance strategy"] = s["Imbalance strategy"].str.replace(" (train folds only)", "")
tex(s, "q2_tuning", size=r"\scriptsize", raw_cols=("Best hyperparameters", "CV Macro-F1"), align="llrP{0.24\\linewidth}crrr")

s = pd.read_csv(T / "q2_val_metrics.csv")
s.columns = ["Model", "Imbalance", "CV Macro-F1", "Accuracy", "Macro-F1", "F1(died)", "ROC-AUC", "PR-AUC"]
s["Imbalance"] = s.Imbalance.str.replace(" (train folds only)", "")
tex(s, "q2_val_metrics")

s = pd.read_csv(T / "q2_val_perclass.csv")
w = s.pivot(index="model", columns="class", values=["precision", "recall", "f1"])
w = w.reindex(["Majority dummy", "Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"])
o = pd.DataFrame({"Model": w.index,
                  "P(surv.)": w[("precision", "survived")].values, "R(surv.)": w[("recall", "survived")].values,
                  "F1(surv.)": w[("f1", "survived")].values, "P(died)": w[("precision", "died")].values,
                  "R(died)": w[("recall", "died")].values, "F1(died)": w[("f1", "died")].values})
tex(o, "q2_perclass")

s = pd.read_csv(T / "q2_imbalance.csv")
s.columns = ["Model", "Intervention", "CV Macro-F1", "CV recall(died)", "Val Acc.", "Val Macro-F1", "Val recall(died)", "FN", "FP"]
s["Intervention"] = s.Intervention.str.replace(" (train folds only)", "")
tex(s, "q2_imbalance", size=r"\scriptsize", fmt={"FN": "{:d}", "FP": "{:d}"})

s = pd.read_csv(T / "q2_errors_sample.csv")
s["Top-3 log-odds contributions"] = s.top3_contributions
s = s[["ID", "error", "p_died", "cause_LET_IS", "AGE", "n_missing", "category", "Top-3 log-odds contributions"]]
s.columns = ["ID", "Error", "p(died)", "Cause", "Age", "#miss", "Category", "Top-3 log-odds contributions"]
s["Error"] = s.Error.str.split(" ").str[0]
s["Age"] = s.Age.astype(int)
tex(s, "q2_errors", size=r"\scriptsize", fmt={"p(died)": "{:.2f}"}, align="rlrrrrP{0.25\\linewidth}P{0.32\\linewidth}")

s = pd.read_csv(T / "q2_error_categories.csv")
s.columns = ["Error type", "Category", "n"]
tex(s, "q2_error_categories", size=r"\scriptsize", align="lP{0.6\\linewidth}r")

s = pd.read_csv(T / "q2_recall_by_cause.csv")
s.columns = ["Cause of death (LET_IS)", "n (val)", "Detected", "Recall", "Median p(died)"]
tex(s, "q2_recall_by_cause")

# ------------------------------- Q3 -------------------------------
a = pd.read_csv(T / "q3_audit.csv")
L = [r"\footnotesize", r"\begin{tabular}{P{0.22\linewidth}P{0.72\linewidth}}", r"\toprule", r"Aspect & Finding \\", r"\midrule"]
L += [f"{esc(r.Aspect)} & {esc(r.Finding)} \\\\" for r in a.itertuples()]
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "q3_audit.tex").write_text("\n".join(L), encoding="utf-8")

s = pd.read_csv(T / "q3_models.csv")
s["Best hyperparameters"] = s.best_params.map(params)
s["CV RMSE"] = [pm(m, d) for m, d in zip(s.cv_RMSE_C, s.cv_RMSE_sd)]
s = s[["model", "Best hyperparameters", "CV RMSE", "train_RMSE_C", "val_MAE_C", "val_RMSE_C", "val_R2"]]
s.columns = ["Model", "Selected hyperparameters", "CV RMSE (°C)", "Train RMSE", "Val MAE", "Val RMSE", "Val R$^2$"]
s.columns = [c.replace("°", r"$^\circ$") for c in s.columns]
tex(s, "q3_models", raw_cols=("Selected hyperparameters", "CV RMSE ($^\\circ$C)"), size=r"\footnotesize")
# fix header escaping of R^2 / degree (already latex)
p = OUT / "q3_models.tex"
p.write_text(p.read_text(encoding="utf-8").replace(r"R\$\^{}2\$", r"R$^2$").replace(r"(\$\^{}\textbackslash{}circ\$C)", r"($^\circ$C)"), encoding="utf-8")

s = pd.read_csv(T / "q3_shrinkage_summary.csv")
s.columns = ["Model", "alpha", "L2 norm", "L1 norm", "Non-zero", "Max |coef|", "Features"]
tex(s, "q3_shrinkage", fmt={"alpha": "{:.4g}", "L2 norm": "{:.3f}", "L1 norm": "{:.3f}", "Max |coef|": "{:.3f}"})

s = pd.read_csv(T / "q3_bootstrap_stability.csv").head(10)
s.columns = ["Feature", "Lasso sel. freq.", "OLS coef sd", "Ridge coef sd", "OLS sign-flip", "Ridge sign-flip"]
tex(s, "q3_stability")

s = pd.read_csv(T / "q3_top_residuals.csv")
s = s[["model", "SubjectID", "actual", "pred", "residual", "aveOralF_same_subject", "T_OR1", "canthiMax1", "T_atm", "Humidity", "Gender"]]
s.columns = ["Model", "Subject", "Actual", "Pred.", "Resid.", "aveOralF", "T_OR1", "canthiMax1", "T_atm", "RH %", "Sex"]
tex(s, "q3_residuals", size=r"\scriptsize", fmt={c: "{:.2f}" for c in s.columns}, raw_cols=())

s = pd.read_csv(T / "q3_residual_by_band.csv")
s.columns = ["Actual temperature band (°C)", "n", "Mean residual (°C)", "MAE (°C)"]
s.columns = [c.replace("°", r"$^\circ$") for c in s.columns]
tex(s, "q3_bands")
p = OUT / "q3_bands.tex"
p.write_text(p.read_text(encoding="utf-8").replace(r"\$\^{}\textbackslash{}circ\$", r"$^\circ$").replace("$\\geq$", "$\\geq$"), encoding="utf-8")


def q4_q5():
    # ------------------------------- Q4 -------------------------------
    s = pd.read_csv(T / "q4_dt_criterion.csv")
    s["CV Macro-F1"] = [pm(m, d) for m, d in zip(s.best_cv_macro_f1, s.sd)]
    s = s[["criterion", "CV Macro-F1", "cv_roc_auc_at_best", "median_cv_macro_f1_all_configs", "best_depth", "best_min_leaf",
           "best_ccp_alpha", "best_class_weight"]]
    s.columns = ["Criterion", "Best CV Macro-F1", "CV AUC", "Median F1 (all cfgs)", "max_depth", "min_leaf", "ccp_alpha", "class_weight"]
    s["max_depth"] = s.max_depth.map(lambda v: "None" if pd.isna(v) else str(int(float(v))))
    s["class_weight"] = s.class_weight.map(lambda v: "None" if pd.isna(v) else str(v))
    tex(s, "q4_criterion", raw_cols=("Best CV Macro-F1",), fmt={"ccp_alpha": "{:.3f}"})

    s = pd.read_csv(T / "q4_tree_paths.csv")
    s = s[["rule", "n_train", "death_rate_train", "n_val", "death_rate_val", "predicted"]]
    s.columns = ["Decision path (root $\\to$ leaf)", "n train", "Death rate (train)", "n val", "Death rate (val)", "Predicted"]
    s.iloc[:, 0] = s.iloc[:, 0].map(lambda r: esc(r).replace(" AND ", r" \textbf{AND} "))
    tex(s, "q4_paths", size=r"\scriptsize", raw_cols=("Decision path (root $\\to$ leaf)",), align="P{0.5\\linewidth}rrrrl")
    p = OUT / "q4_paths.tex"
    p.write_text(p.read_text(encoding="utf-8").replace(r"Decision path (root \$\textbackslash{}to\$ leaf)", r"Decision path (root $\to$ leaf)"), encoding="utf-8")

    s = pd.read_csv(T / "q4_rf_max_features.csv")
    s.columns = ["max_features", "Mean tree corr.", "Single-tree val AUC", "Forest val AUC", "Forest OOB AUC", "Forest train AUC", "Forest val F1"]
    tex(s, "q4_rf_mf")
    s = pd.read_csv(T / "q4_rf_depth.csv")
    s.columns = ["max_depth", "Train AUC", "OOB AUC", "Val AUC", "Train Macro-F1", "Val Macro-F1"]
    tex(s, "q4_rf_depth")
    s = pd.read_csv(T / "q4_rf_ntrees.csv")
    s = s[s.n_trees.isin([1, 5, 10, 50, 100, 300, 500])]
    s.columns = ["Trees", "Val AUC", "Train AUC", "Val Macro-F1", "Train Macro-F1"]
    tex(s, "q4_rf_ntrees")

    s = pd.read_csv(T / "q4_boosting_curves.csv")
    s = s[s.n_estimators.isin([10, 50, 200, 600])]
    w = s.pivot_table(index=["model", "learning_rate"], columns="n_estimators", values="val_auc").reset_index()
    w.columns = ["Model", "Learning rate"] + [f"AUC@{c}" for c in w.columns[2:]]
    tex(w, "q4_boost", fmt={"Learning rate": "{:.2f}"})

    s = pd.read_csv(T / "q4_comparison.csv")
    s = s[["model", "cv_macro_f1", "train_macro_f1", "val_accuracy", "val_macro_f1", "val_roc_auc", "val_pr_auc", "fit_s", "infer_ms_per_1000"]]
    s.columns = ["Model", "CV Macro-F1", "Train Macro-F1", "Val Acc.", "Val Macro-F1", "Val AUC", "Val PR-AUC", "Fit (s)", "Infer (ms/1k)"]
    tex(s, "q4_comparison", size=r"\scriptsize", fmt={"Fit (s)": "{:.3f}", "Infer (ms/1k)": "{:.2f}"})

    s = pd.read_csv(T / "q4_importance_top10.csv")
    s.columns = ["Model", "Feature", "Perm. AUC drop", "Perm. rank", "Impurity imp.", "Impurity rank"]
    tex(s, "q4_importance", size=r"\scriptsize", fmt={"Perm. AUC drop": "{:.4f}", "Impurity imp.": "{:.4f}"})
    s = pd.read_csv(T / "q4_importance_agreement.csv")
    s.columns = ["Model", "Spearman (impurity vs perm.)", "Top-10 overlap", "Features with perm. $\\leq 0$"]
    tex(s, "q4_agreement", raw_cols=())
    p = OUT / "q4_agreement.tex"
    p.write_text(p.read_text(encoding="utf-8").replace(r"perm. \$\textbackslash{}leq 0\$", r"perm. $\leq 0$"), encoding="utf-8")

    s = pd.read_csv(T / "q4_importance_misleading.csv")
    (OUT / "q4_misleading_raw.csv").write_text(s.to_csv(index=False), encoding="utf-8")

    # ------------------------------- Q5 -------------------------------
    s = pd.read_csv(T / "q5_cv_compare.csv")
    o = pd.DataFrame({"Model": s.model, "Family": s.family,
                      "Macro-F1": [pm(m, d) for m, d in zip(s.macro_f1_mean, s.macro_f1_sd)],
                      "ROC-AUC": [pm(m, d) for m, d in zip(s.roc_auc_mean, s.roc_auc_sd)],
                      "PR-AUC": [pm(m, d) for m, d in zip(s.pr_auc_mean, s.pr_auc_sd)],
                      "Accuracy": [pm(m, d) for m, d in zip(s.accuracy_mean, s.accuracy_sd)]})
    tex(o, "q5_cv", raw_cols=("Macro-F1", "ROC-AUC", "PR-AUC", "Accuracy"), align="llcccc", size=r"\scriptsize")

    s = pd.read_csv(T / "q5_robustness.csv")
    s = s[s.scenario == "missing"].pivot(index="model", columns="severity", values="macro_f1").reset_index()
    s.columns = ["Model"] + [f"{int(100 * c)}\\% missing" for c in s.columns[1:]]
    tex(s, "q5_robust", raw_cols=())
    p = OUT / "q5_robust.tex"
    p.write_text(p.read_text(encoding="utf-8").replace(r"\textbackslash{}\%", r"\%"), encoding="utf-8")

    s = pd.read_csv(T / "q5_bootstrap.csv")
    s = s[["A", "B", "source", "metric", "observed_diff", "ci_low", "ci_high", "share_diff_gt_0", "B_valid"]]
    s.columns = ["Model A", "Model B", "Predictions", "Metric", "A $-$ B", "95% CI low", "95% CI high", "P*(A>B)", "Resamples"]
    tex(s, "q5_bootstrap", size=r"\scriptsize", fmt={"A $-$ B": "{:+.3f}", "95% CI low": "{:+.3f}", "95% CI high": "{:+.3f}"})
    p = OUT / "q5_bootstrap.tex"
    p.write_text(p.read_text(encoding="utf-8").replace(r"A \$-\$ B", r"A $-$ B"), encoding="utf-8")

    s = pd.read_csv(T / "q5_mcda.csv")
    raw = s[["model", "val_macro_f1", "cv_macro_f1", "robust_mean_corrupted_f1", "cv_f1_sd", "interpretability_1to5",
             "fit_s", "infer_ms_per_1000", "simplicity_1to5"]].copy()
    raw.columns = ["Model", "Val F1", "CV F1", "Corrupted F1", "CV F1 sd", "Interp. (1-5)", "Fit (s)", "ms/1k", "Simplicity (1-5)"]
    tex(raw, "q5_mcda_raw", size=r"\scriptsize", fmt={"Fit (s)": "{:.3f}", "ms/1k": "{:.2f}", "Interp. (1-5)": "{:d}", "Simplicity (1-5)": "{:d}"})
    u = s[["model", "performance", "robustness", "stability", "interpretability", "train_cost", "inference_cost", "simplicity", "score"]].copy()
    u.columns = ["Model", "Perf.", "Robust.", "Stab.", "Interp.", "Train cost", "Infer. cost", "Simpl.", "Weighted score"]
    tex(u, "q5_mcda_util", size=r"\scriptsize", fmt={c: "{:.2f}" for c in u.columns[1:]})
    w = pd.read_csv(T / "q5_mcda_weights.csv")
    oat = pd.read_csv(T / "q5_mcda_oat.csv")
    g = oat.groupby("criterion").apply(lambda x: ", ".join(f"{'only' if np.isinf(f) else 'x' + format(f, 'g')}: {wn}" for f, wn in zip(x.factor, x.winner)), include_groups=False)
    w["One-at-a-time change: winner"] = w.criterion.map(g)
    w.columns = ["Criterion", "Base weight", "One-at-a-time change (factor: winner)"]
    tex(w, "q5_weights", size=r"\scriptsize", fmt={"Base weight": "{:.2f}"}, align="lrP{0.62\\linewidth}")
    s = pd.read_csv(T / "q5_mcda_sensitivity.csv")
    s.columns = ["Model"] + list(s.columns[1:])
    tex(s, "q5_sensitivity", size=r"\scriptsize")

    s = pd.read_csv(T / "q5_final_test.csv")
    s["Macro-F1 95% CI"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(s.macro_f1_ci_low, s.macro_f1_ci_high)]
    s = s[["model", "selected", "accuracy", "macro_f1", "Macro-F1 95% CI", "f1_died", "recall_died", "roc_auc", "pr_auc", "FN", "FP"]]
    s.columns = ["Model", "Selected", "Accuracy", "Macro-F1", "Macro-F1 95% CI", "F1(died)", "Recall(died)", "ROC-AUC", "PR-AUC", "FN", "FP"]
    s["Selected"] = s.Selected.fillna("")
    tex(s, "q5_final", size=r"\scriptsize", raw_cols=("Macro-F1 95% CI",))
    s = pd.read_csv(T / "q5_final_test_refit_trainval.csv")
    s.columns = ["Model", "Accuracy", "Macro-F1", "F1(died)", "ROC-AUC", "PR-AUC"]
    tex(s, "q5_final_refit", size=r"\scriptsize")
    s = pd.read_csv(T / "q3_final_test.csv")
    s.columns = ["Model", "MAE (°C)", "RMSE (°C)", "R2"]
    s.columns = [c.replace("°", "deg ") for c in s.columns]
    tex(s, "q3_final")


if __name__ == "__main__":
    import sys
    if (T / "q5_final_test.csv").exists():
        q4_q5()
    print("tables written to", OUT)
