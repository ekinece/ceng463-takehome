"""Question 2 - fundamental classifiers, metrics, imbalance, error analysis.

Protocol: hyperparameters by 5-fold stratified CV on TRAIN (selection metric
Macro-F1); every candidate is then refit on TRAIN and assessed on VALIDATION.
The test split is not loaded by this script.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (C, CLASS_NAMES, GREY, MOD, SEED, RandomOverSampler, Timer,
                    load_mi, prep_dense, prep_discrete, save_json, save_table,
                    savefig, scores)

CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc",
           "pr_auc": "average_precision", "recall_died": "recall",
           "accuracy": "accuracy"}


def search_space(d):
    cont, ordc, binc = d["cont"], d["ord"], d["bin"]
    dense = lambda: prep_dense(cont, ordc, binc)
    disc = lambda: prep_discrete(cont, ordc, binc)
    S = {}
    # ---- Logistic regression: C x penalty (L2 / L1), imbalance strategy ----
    lr_grid = {"clf__C": list(np.logspace(-3, 1, 9)), "clf__l1_ratio": [0.0, 1.0]}
    S["Logistic Regression"] = {
        "none": (Pipeline([("pre", dense()), ("clf", LogisticRegression(solver="liblinear", max_iter=5000))]), lr_grid),
        "class_weight": (Pipeline([("pre", dense()), ("clf", LogisticRegression(solver="liblinear", max_iter=5000, class_weight="balanced"))]), lr_grid),
        "oversample": (RandomOverSampler(Pipeline([("pre", dense()), ("clf", LogisticRegression(solver="liblinear", max_iter=5000))])),
                       {f"estimator__{k}": v for k, v in lr_grid.items()}),
    }
    # ---- Naive Bayes, representation 1: Gaussian on dense one-hot/scaled ----
    g_grid = {"clf__var_smoothing": list(np.logspace(-9, 0, 10))}
    S["Gaussian NB"] = {
        "none": (Pipeline([("pre", dense()), ("clf", GaussianNB())]), g_grid),
        "class_weight": (Pipeline([("pre", dense()), ("clf", GaussianNB(priors=[0.5, 0.5]))]), g_grid),
        "oversample": (RandomOverSampler(Pipeline([("pre", dense()), ("clf", GaussianNB())])),
                       {f"estimator__{k}": v for k, v in g_grid.items()}),
    }
    # ---- Naive Bayes, representation 2: Bernoulli on fully discretised one-hot ----
    b_grid = {"pre__cont__kb__n_bins": [3, 5, 8], "clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]}
    S["Bernoulli NB"] = {
        "none": (Pipeline([("pre", disc()), ("clf", BernoulliNB())]), b_grid),
        "class_weight": (Pipeline([("pre", disc()), ("clf", BernoulliNB(fit_prior=False))]), b_grid),
        "oversample": (RandomOverSampler(Pipeline([("pre", disc()), ("clf", BernoulliNB())])),
                       {f"estimator__{k}": v for k, v in b_grid.items()}),
    }
    # ---- k-NN: k x weighting x distance; no class_weight in k-NN ----
    k_grid = {"clf__n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61], "clf__weights": ["uniform", "distance"],
              "clf__p": [1, 2]}
    S["k-NN"] = {
        "none": (Pipeline([("pre", dense()), ("clf", KNeighborsClassifier())]), k_grid),
        "oversample": (RandomOverSampler(Pipeline([("pre", dense()), ("clf", KNeighborsClassifier())])),
                       {f"estimator__{k}": v for k, v in k_grid.items()}),
    }
    return S


def strategy_label(s):
    return {"none": "none", "class_weight": "class weights / equal priors",
            "oversample": "random oversampling (train folds only)"}[s]


def main():
    d = load_mi()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    S = search_space(d)

    tune_rows, imb_rows, fitted = [], [], {}
    for fam, strategies in S.items():
        for strat, (est, grid) in strategies.items():
            gs = GridSearchCV(est, grid, scoring=SCORING, refit="macro_f1", cv=CV, n_jobs=-1)
            with Timer() as t:
                gs.fit(Xtr, ytr)
            cvr = pd.DataFrame(gs.cv_results_)
            cvr.to_csv(f"../results/tables/q2_cvgrid_{fam.replace(' ', '_')}_{strat}.csv", index=False)
            b = gs.best_index_
            row = {"model": fam, "imbalance": strat, "n_configs": len(cvr),
                   "best_params": {k.replace("estimator__", ""): (round(v, 6) if isinstance(v, float) else v)
                                   for k, v in gs.best_params_.items()},
                   "search_s": t.s}
            for m in SCORING:
                row[f"cv_{m}"] = cvr.loc[b, f"mean_test_{m}"]
                row[f"cv_{m}_sd"] = cvr.loc[b, f"std_test_{m}"]
            p = gs.best_estimator_.predict_proba(Xva)[:, 1]
            pr = gs.best_estimator_.predict(Xva)
            s = scores(yva, pr, p)
            cm = confusion_matrix(yva, pr)
            row.update({f"val_{k}": v for k, v in s.items()})
            row.update({"val_recall_died": cm[1, 1] / cm[1].sum(), "val_FN": cm[1, 0], "val_FP": cm[0, 1]})
            tune_rows.append(row)
            fitted[(fam, strat)] = gs.best_estimator_
            print(f"{fam:20s} {strat:13s} cvF1={row['cv_macro_f1']:.3f}±{row['cv_macro_f1_sd']:.3f} "
                  f"cvAUC={row['cv_roc_auc']:.3f} valF1={s['macro_f1']:.3f} {row['best_params']}")
    tune = pd.DataFrame(tune_rows)

    # ---- finalized candidate per family = best CV Macro-F1 over strategies ----
    final = {}
    for fam in S:
        sub = tune[tune.model == fam]
        r = sub.loc[sub.cv_macro_f1.idxmax()]
        final[fam] = (r.imbalance, fitted[(fam, r.imbalance)], r.best_params)
    # Naive Bayes "representation" choice: pick the better NB representation by CV
    nb_best = max(["Gaussian NB", "Bernoulli NB"],
                  key=lambda f: tune[(tune.model == f)].cv_macro_f1.max())
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    dcv = {}
    from sklearn.model_selection import cross_validate
    dres = cross_validate(DummyClassifier(strategy="most_frequent"), Xtr, ytr, cv=CV, scoring=SCORING)
    final_order = ["Majority dummy", "Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"]

    # tuning summary table
    tsum = tune.copy()
    tsum["best_params"] = tsum.best_params.astype(str)
    tsum["imbalance"] = tsum.imbalance.map(strategy_label)
    save_table(tsum[["model", "imbalance", "n_configs", "best_params", "cv_macro_f1", "cv_macro_f1_sd",
                     "cv_roc_auc", "cv_pr_auc", "cv_recall_died", "search_s"]], "q2_tuning")

    # ---- Q2(d): imbalance intervention table (same tuning, val outcomes) ----
    imb = tune[["model", "imbalance", "cv_macro_f1", "cv_recall_died", "val_accuracy", "val_macro_f1",
                "val_recall_died", "val_FN", "val_FP"]].copy()
    imb["imbalance"] = imb.imbalance.map(strategy_label)
    # threshold moving for LR (unweighted model): threshold tuned on OOF train predictions
    lr_none = fitted[("Logistic Regression", "none")]
    oof = cross_val_predict(lr_none, Xtr, ytr, cv=CV, method="predict_proba")[:, 1]
    ths = np.linspace(0.05, 0.6, 56)
    th = ths[np.argmax([f1_score(ytr, (oof >= t).astype(int), average="macro") for t in ths])]
    pv = lr_none.predict_proba(Xva)[:, 1]
    prt = (pv >= th).astype(int)
    cm = confusion_matrix(yva, prt)
    imb = pd.concat([imb, pd.DataFrame([{
        "model": "Logistic Regression", "imbalance": f"threshold moving (t={th:.2f}, tuned on OOF train)",
        "cv_macro_f1": f1_score(ytr, (oof >= th).astype(int), average="macro"),
        "cv_recall_died": ((oof >= th) & (ytr == 1)).sum() / ytr.sum(),
        "val_accuracy": (prt == yva).mean(), "val_macro_f1": f1_score(yva, prt, average="macro"),
        "val_recall_died": cm[1, 1] / cm[1].sum(), "val_FN": cm[1, 0], "val_FP": cm[0, 1]}])])
    dp = dummy.predict(Xva)
    cm = confusion_matrix(yva, dp)
    imb = pd.concat([pd.DataFrame([{"model": "Majority dummy", "imbalance": "none",
                                    "cv_macro_f1": dres["test_macro_f1"].mean(), "cv_recall_died": 0.0,
                                    "val_accuracy": (dp == yva).mean(), "val_macro_f1": f1_score(yva, dp, average="macro"),
                                    "val_recall_died": 0.0, "val_FN": cm[1, 0], "val_FP": cm[0, 1]}]), imb])
    save_table(imb, "q2_imbalance")

    # ---- Q2(c): metrics of finalized candidates on validation ----
    models = {"Majority dummy": dummy}
    for fam in ["Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"]:
        models[fam] = final[fam][1]
    met, pcls, preds = [], [], {"ID": d["id_val"], "y": yva}
    for name, m in models.items():
        with Timer() as t:
            p = m.predict_proba(Xva)[:, 1]
            pr = m.predict(Xva)
        s = scores(yva, pr, p)
        imbs = "-" if name == "Majority dummy" else strategy_label(final[name][0])
        cvf1 = dres["test_macro_f1"].mean() if name == "Majority dummy" else tune[(tune.model == name) & (tune.imbalance == final[name][0])].cv_macro_f1.iloc[0]
        met.append({"model": name, "imbalance": imbs, "cv_macro_f1": cvf1, **s})
        P, R, F, N = precision_recall_fscore_support(yva, pr, zero_division=0)
        for k, cname in enumerate(CLASS_NAMES):
            pcls.append({"model": name, "class": cname, "support": N[k], "precision": P[k], "recall": R[k], "f1": F[k]})
        preds[f"p_{name}"] = p
        preds[f"yhat_{name}"] = pr
    met = pd.DataFrame(met)
    save_table(met, "q2_val_metrics")
    save_table(pd.DataFrame(pcls), "q2_val_perclass")
    pd.DataFrame(preds).to_csv("../results/preds_val_q2.csv", index=False)
    print(met.round(3).to_string())

    # persist finalized candidates for Q4/Q5
    best = {}
    for fam in ["Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"]:
        strat, est, params = final[fam]
        joblib.dump(est, MOD / f"q2_{fam.replace(' ', '_')}.joblib")
        best[fam] = {"imbalance": strat, "params": params,
                     "cv_macro_f1": float(tune[(tune.model == fam) & (tune.imbalance == strat)].cv_macro_f1.iloc[0])}
    best["nb_representation_selected"] = nb_best
    # Rule: hyperparameters by CV on train; cross-family comparison on the
    # validation split (not used for any tuning). Test is never consulted.
    for fam in ["Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"]:
        best[fam]["val_macro_f1"] = float(met.loc[met.model == fam, "macro_f1"].iloc[0])
    best["strongest_non_tree"] = max(["Logistic Regression", "Gaussian NB", "Bernoulli NB", "k-NN"],
                                     key=lambda f: best[f]["val_macro_f1"])
    save_json(best, "q2_best.json")
    print("strongest non-tree (by validation Macro-F1):", best["strongest_non_tree"])

    # ---- figures: confusion matrices, ROC and PR curves ----
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.5))
    for ax, (name, m) in zip(axes, models.items()):
        ConfusionMatrixDisplay(confusion_matrix(yva, m.predict(Xva)), display_labels=CLASS_NAMES).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=8)
        ax.grid(False)
        if name != "Majority dummy":
            ax.set_ylabel("")
            ax.set_yticklabels([])
    fig.suptitle("Validation confusion matrices (n=340, 54 deaths)", fontsize=9)
    savefig(fig, "q2_confusion")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for i, (name, m) in enumerate(list(models.items())[1:]):
        p = m.predict_proba(Xva)[:, 1]
        fpr, tpr, _ = roc_curve(yva, p)
        pr_, rc_, _ = precision_recall_curve(yva, p)
        s = scores(yva, m.predict(Xva), p)
        a1.plot(fpr, tpr, color=C[i], lw=1.6, label=f"{name} ({s['roc_auc']:.3f})")
        a2.plot(rc_, pr_, color=C[i], lw=1.6, label=f"{name} ({s['pr_auc']:.3f})")
    a1.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    a2.axhline(yva.mean(), color=GREY, ls="--", lw=1, label=f"no-skill ({yva.mean():.3f})")
    a1.set(xlabel="false-positive rate", ylabel="true-positive rate (recall of died)", title="ROC (AUC)")
    a2.set(xlabel="recall (died)", ylabel="precision (died)", title="Precision-recall (average precision)")
    a1.legend(loc="lower right", fontsize=7)
    a2.legend(loc="upper right", fontsize=7)
    savefig(fig, "q2_roc_pr")

    # CV curve for k-NN neighbourhood size (unweighted strategy, best p)
    kc = pd.read_csv("../results/tables/q2_cvgrid_k-NN_none.csv")
    fig, ax = plt.subplots(figsize=(5, 2.8))
    for i, (w, p_) in enumerate([("uniform", 1), ("distance", 1), ("uniform", 2), ("distance", 2)]):
        s = kc[(kc.param_clf__weights == w) & (kc.param_clf__p == p_)].sort_values("param_clf__n_neighbors")
        ax.plot(s.param_clf__n_neighbors, s.mean_test_roc_auc, marker="o", color=C[i], lw=1.5,
                label=f"{w}, {'manhattan' if p_ == 1 else 'euclidean'}")
    ax.set(xscale="log", xlabel="k (neighbours)", ylabel="CV ROC-AUC", title="k-NN: neighbourhood size vs CV ROC-AUC")
    ax.legend(fontsize=7)
    savefig(fig, "q2_knn_k")

    # ---- Q2(e): error analysis on VALIDATION for the LR candidate ----
    error_analysis(d, final["Logistic Regression"][1], final["Logistic Regression"][0])


def error_analysis(d, model, strat):
    Xva, yva = d["X_val"], d["y_val"]
    df = d["df"].set_index("ID")
    pipe = model.estimator_ if isinstance(model, RandomOverSampler) else model
    pre, clf = pipe["pre"], pipe["clf"]
    Z = pre.transform(Xva)
    names = pre.get_feature_names_out()
    contrib = Z * clf.coef_[0]                 # per-feature log-odds contribution
    p = model.predict_proba(Xva)[:, 1]
    yhat = model.predict(Xva)
    err = np.flatnonzero(yhat != yva)
    nmiss = Xva.isna().sum(axis=1).to_numpy()
    med_miss = np.median(nmiss)

    def is_missing_feat(n):
        return n.startswith("missingindicator") or n.endswith("_-1.0")

    rows = []
    for i in err:
        pid = d["id_val"][i]
        order = np.argsort(-np.abs(contrib[i]))[:3]
        top = [f"{names[j]} ({contrib[i, j]:+.2f})" for j in order]
        miss_share = np.abs(contrib[i, [j for j in range(len(names)) if is_missing_feat(names[j])]]).sum() / np.abs(contrib[i]).sum()
        x = Xva.iloc[i]
        cause = int(df.loc[pid, "LET_IS"])
        if yva[i] == 1:
            kind = "FN (missed death)"
            if cause in (3, 5, 6, 7):
                cat = "sudden/mechanical death (rupture, embolism, asystole, VF) - few admission signs"
            elif miss_share > 0.25:
                cat = "missing-data driven"
            else:
                cat = "progressive failure under-weighted"
        else:
            kind = "FP (false alarm)"
            if (x.get("K_SH_POST", 0) == 1) or (x.get("O_L_POST", 0) == 1) or (x.get("S_AD_ORIT", 999) == 0):
                cat = "severe presentation (shock / pulmonary oedema) but survived"
            elif miss_share > 0.25:
                cat = "missing-data driven"
            elif x.get("AGE", 0) >= 70:
                cat = "old age + comorbid history"
            else:
                cat = "diffuse weak evidence"
        rows.append({"ID": pid, "error": kind, "p_died": p[i], "cause_LET_IS": cause, "AGE": x.get("AGE"),
                     "SEX": x.get("SEX"), "n_missing": nmiss[i], "shock_at_admission": x.get("K_SH_POST"),
                     "sys_BP_ICU": x.get("S_AD_ORIT"), "missing_contrib_share": miss_share,
                     "category": cat, "top3_contributions": "; ".join(top)})
    E = pd.DataFrame(rows).sort_values(["error", "p_died"], ascending=[True, False])
    save_table(E, "q2_errors_all", floatfmt="{:.2f}")
    # balanced sample of >=12 cases for the report: 6 most confident FN, 6 most confident FP
    fn = E[E.error.str.startswith("FN")].sort_values("p_died").head(6)
    fp = E[E.error.str.startswith("FP")].sort_values("p_died", ascending=False).head(6)
    save_table(pd.concat([fn, fp])[["ID", "error", "p_died", "cause_LET_IS", "AGE", "n_missing", "category",
                                    "top3_contributions"]], "q2_errors_sample", floatfmt="{:.2f}")
    cat = E.groupby(["error", "category"]).size().rename("n").reset_index()
    save_table(cat, "q2_error_categories")
    print(cat.to_string())

    # recall by cause of death among validation deaths
    causes = df.loc[d["id_val"], "LET_IS"].to_numpy()
    rc = []
    names_c = {1: "cardiogenic shock", 2: "pulmonary oedema", 3: "myocardial rupture", 4: "progressive CHF",
               5: "thromboembolism", 6: "asystole", 7: "ventricular fibrillation"}
    for c in range(1, 8):
        m = causes == c
        if m.sum():
            rc.append({"cause": f"{c} {names_c[c]}", "n_val": int(m.sum()), "detected": int(yhat[m].sum()),
                       "recall": yhat[m].mean(), "median_p": float(np.median(p[m]))})
    save_table(pd.DataFrame(rc), "q2_recall_by_cause")
    print(pd.DataFrame(rc).to_string())

    # error rate vs number of missing inputs
    bins = pd.cut(nmiss, [-1, 2, 5, 10, 200], labels=["0-2", "3-5", "6-10", ">10"])
    g = pd.DataFrame({"bin": bins, "err": yhat != yva, "y": yva}).groupby("bin", observed=True).agg(
        n=("err", "size"), error_rate=("err", "mean"), death_rate=("y", "mean")).reset_index()
    save_table(g, "q2_error_by_missing")
    print(g.to_string())


if __name__ == "__main__":
    main()
