"""Question 4 - decision trees, bagging (random forest) and boosting.

Same protocol as Q2: tree representation (prep_tree) inside pipelines,
hyperparameters by 5-fold stratified CV on TRAIN (Macro-F1), comparison and
importance analysis on VALIDATION. The test split is not loaded.
"""
import itertools

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.utils.class_weight import compute_sample_weight

from common import (C, CLASS_NAMES, GREY, MOD, SEED, Timer, load_json, load_mi,
                    prep_tree, save_json, save_table, savefig, scores)

CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision",
           "recall_died": "recall", "accuracy": "accuracy"}


def pipe(d, clf):
    return Pipeline([("pre", prep_tree(d["cont"], d["ord"], d["bin"])), ("clf", clf)])


def run_search(name, est, grid, Xtr, ytr, weighted=False):
    gs = GridSearchCV(est, grid, scoring=SCORING, refit="macro_f1", cv=CV, n_jobs=-1, return_train_score=True)
    params = {"clf__sample_weight": compute_sample_weight("balanced", ytr)} if weighted else {}
    with Timer() as t:
        gs.fit(Xtr, ytr, **params)
    cvr = pd.DataFrame(gs.cv_results_)
    cvr.to_csv(f"../results/tables/q4_cvgrid_{name}.csv", index=False)
    print(f"{name:28s} {len(cvr):4d} cfgs {t.s:6.1f}s  cvF1={gs.best_score_:.3f}  {gs.best_params_}")
    return gs, cvr, t.s


def main():
    d = load_mi()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    searches = {}

    # ---------------- b) single decision tree ----------------
    dt_grid = {"clf__criterion": ["gini", "entropy", "log_loss"],
               "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
               "clf__min_samples_leaf": [1, 5, 10, 20, 40],
               "clf__ccp_alpha": [0.0, 0.001, 0.003, 0.01],
               "clf__class_weight": [None, "balanced"]}
    searches["Decision Tree"] = run_search("Decision_Tree", pipe(d, DecisionTreeClassifier(random_state=SEED)),
                                           dt_grid, Xtr, ytr)
    cvr = searches["Decision Tree"][1]
    crit = []
    for c in ["gini", "entropy", "log_loss"]:
        s = cvr[cvr.param_clf__criterion == c]
        b = s.loc[s.mean_test_macro_f1.idxmax()]
        crit.append({"criterion": c, "best_cv_macro_f1": b.mean_test_macro_f1, "sd": b.std_test_macro_f1,
                     "cv_roc_auc_at_best": b.mean_test_roc_auc, "median_cv_macro_f1_all_configs": s.mean_test_macro_f1.median(),
                     "best_depth": "None" if pd.isna(b.param_clf__max_depth) else str(int(b.param_clf__max_depth)),
                     "best_min_leaf": b.param_clf__min_samples_leaf, "best_ccp_alpha": b.param_clf__ccp_alpha,
                     "best_class_weight": "None" if pd.isna(b.param_clf__class_weight) else str(b.param_clf__class_weight)})
    save_table(pd.DataFrame(crit), "q4_dt_criterion")
    print(pd.DataFrame(crit).round(3).to_string())

    # depth curve (train vs CV) for best other settings
    bp = searches["Decision Tree"][0].best_params_
    s = cvr[(cvr.param_clf__criterion == bp["clf__criterion"]) & (cvr.param_clf__min_samples_leaf == bp["clf__min_samples_leaf"])
            & (cvr.param_clf__ccp_alpha == 0.0) & (cvr.param_clf__class_weight.astype(str) == str(bp["clf__class_weight"]))]
    s = s.assign(depth=s.param_clf__max_depth.fillna(30).astype(float)).sort_values("depth")

    small_tree(d)

    # ---------------- c) random forest ----------------
    rf_grid = {"clf__max_depth": [4, 8, 16, None], "clf__max_features": ["sqrt", 0.05, 0.2, 0.5],
               "clf__min_samples_leaf": [1, 3, 10], "clf__class_weight": [None, "balanced_subsample"]}
    searches["Random Forest"] = run_search("Random_Forest",
                                           pipe(d, RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)),
                                           rf_grid, Xtr, ytr)
    rf_studies(d, searches["Random Forest"][0].best_estimator_)

    # ---------------- d) boosting ----------------
    ada_grid = {"clf__estimator": [DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=2),
                                   DecisionTreeClassifier(max_depth=3)],
                "clf__n_estimators": [50, 100, 200, 400], "clf__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0]}
    gb_grid = {"clf__n_estimators": [100, 200, 400], "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
               "clf__max_depth": [2, 3], "clf__subsample": [0.7, 1.0]}
    for nm, est, grid in [("AdaBoost", AdaBoostClassifier(random_state=SEED), ada_grid),
                          ("Gradient Boosting", GradientBoostingClassifier(random_state=SEED), gb_grid)]:
        cand = {}
        for w in (False, True):
            cand[w] = run_search(f"{nm.replace(' ', '_')}_{'balanced' if w else 'none'}", pipe(d, clone(est)), grid,
                                 Xtr, ytr, weighted=w)
        wbest = max(cand, key=lambda w: cand[w][0].best_score_)
        searches[nm] = cand[wbest] + (wbest,)
        print(f"  {nm}: chosen sample weighting = {'balanced' if wbest else 'none'}")
    boosting_curves(d, searches)

    # ---------------- e) comparison ----------------
    finals = {}
    for nm in ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]:
        gs = searches[nm][0]
        weighted = nm in ("AdaBoost", "Gradient Boosting") and searches[nm][3]
        finals[nm] = (clone(gs.best_estimator_), weighted, gs.best_params_, gs.best_score_)
    q2 = load_json("q2_best.json")
    ref = q2["strongest_non_tree"]
    ref_model = joblib.load(MOD / f"q2_{ref.replace(' ', '_')}.joblib")
    finals[f"{ref} (Q2 reference)"] = (clone(ref_model), False, q2[ref]["params"], q2[ref]["cv_macro_f1"])

    rows, fitted, preds = [], {}, {"ID": d["id_val"], "y": yva}
    for nm, (est, weighted, params, cvf1) in finals.items():
        fit_t = []
        for rep in range(3):
            m = clone(est)
            kw = {"clf__sample_weight": compute_sample_weight("balanced", ytr)} if weighted else {}
            with Timer() as t:
                m.fit(Xtr, ytr, **kw)
            fit_t.append(t.s)
        inf_t = []
        for rep in range(5):
            with Timer() as t:
                p = m.predict_proba(Xva)[:, 1]
            inf_t.append(t.s)
        pr = m.predict(Xva)
        ptr = m.predict_proba(Xtr)[:, 1]
        s = scores(yva, pr, p)
        rows.append({"model": nm, "cv_macro_f1": cvf1, "train_macro_f1": f1_score(ytr, m.predict(Xtr), average="macro"),
                     "train_roc_auc": roc_auc_score(ytr, ptr), **{f"val_{k}": v for k, v in s.items()},
                     "fit_s": np.median(fit_t), "infer_ms_per_1000": 1000 * np.median(inf_t) / len(Xva) * 1000 / 1000})
        fitted[nm] = m
        preds[f"p_{nm}"] = p
        preds[f"yhat_{nm}"] = pr
    comp = pd.DataFrame(rows)
    comp["infer_ms_per_1000"] = comp["infer_ms_per_1000"]  # ms per 1000 rows
    save_table(comp, "q4_comparison")
    print(comp.round(4).to_string())
    pd.DataFrame(preds).to_csv("../results/preds_val_q4.csv", index=False)
    best = {}
    for nm in ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]:
        est, weighted, params, cvf1 = finals[nm]
        joblib.dump(fitted[nm], MOD / f"q4_{nm.replace(' ', '_')}.joblib")
        best[nm] = {"params": {k: str(v) for k, v in params.items()}, "sample_weight_balanced": bool(weighted),
                    "cv_macro_f1": float(cvf1),
                    "val_macro_f1": float(comp.loc[comp.model == nm, "val_macro_f1"].iloc[0])}
    save_json(best, "q4_best.json")

    importance(d, fitted)


# ------------------------------------------------------------------------
def small_tree(d):
    """A deliberately small (depth-3) tree for interpretation."""
    Xtr, ytr = d["X_train"], d["y_train"]
    m = pipe(d, DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced",
                                       criterion="entropy", random_state=SEED)).fit(Xtr, ytr)
    names = list(m["pre"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(13, 5.2))
    plot_tree(m["clf"], feature_names=names, class_names=CLASS_NAMES, filled=True, rounded=True, fontsize=7,
              impurity=False, proportion=False, ax=ax)
    ax.set_title("Depth-3 tree (entropy, balanced class weights, min_samples_leaf=20); values are weighted counts")
    savefig(fig, "q4_small_tree")
    (MOD / "q4_small_tree_rules.txt").write_text(export_text(m["clf"], feature_names=names, show_weights=True))
    # decision paths: each leaf -> rule, n train, death rate (unweighted)
    t = m["clf"].tree_
    leaf = m["clf"].apply(m["pre"].transform(Xtr))
    Xva_leaf = m["clf"].apply(m["pre"].transform(d["X_val"]))
    rows = []

    def walk(node, rule):
        if t.children_left[node] == -1:
            on = leaf == node
            ov = Xva_leaf == node
            rows.append({"leaf": node, "rule": " AND ".join(rule), "n_train": int(on.sum()),
                         "death_rate_train": ytr[on].mean(), "n_val": int(ov.sum()),
                         "death_rate_val": d["y_val"][ov].mean() if ov.any() else np.nan,
                         "predicted": CLASS_NAMES[int(np.argmax(t.value[node][0]))]})
            return
        f, th = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], rule + [f"{f} <= {th:.2f}"])
        walk(t.children_right[node], rule + [f"{f} > {th:.2f}"])

    walk(0, [])
    P = pd.DataFrame(rows).sort_values("death_rate_train", ascending=False)
    save_table(P, "q4_tree_paths")
    print(P.round(3).to_string())


# ------------------------------------------------------------------------
def rf_studies(d, best_rf):
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    bp = best_rf["clf"].get_params()
    pre = clone(best_rf["pre"]).fit(Xtr)
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    rows = []

    def forest(**kw):
        params = dict(n_estimators=300, max_depth=bp["max_depth"], max_features=bp["max_features"],
                      min_samples_leaf=bp["min_samples_leaf"], class_weight=bp["class_weight"],
                      random_state=SEED, n_jobs=-1, oob_score=True)
        params.update(kw)
        return RandomForestClassifier(**params).fit(Ztr, ytr)

    def tree_corr(rf):
        P = np.array([t.predict_proba(Zva)[:, 1] for t in rf.estimators_])
        cc = np.corrcoef(P)
        iu = np.triu_indices_from(cc, 1)
        indiv = np.mean([roc_auc_score(yva, p) for p in P[:60]])
        return np.nanmean(cc[iu]), indiv

    # (1) number of trees: cumulative ensemble of one 500-tree forest
    rf = forest(n_estimators=500)
    P = np.array([t.predict_proba(Zva)[:, 1] for t in rf.estimators_])
    Pt = np.array([t.predict_proba(Ztr)[:, 1] for t in rf.estimators_])
    ns = [1, 2, 3, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500]
    ntree = []
    for n in ns:
        pv, pt = P[:n].mean(0), Pt[:n].mean(0)
        ntree.append({"n_trees": n, "val_roc_auc": roc_auc_score(yva, pv), "train_roc_auc": roc_auc_score(ytr, pt),
                      "val_macro_f1": f1_score(yva, (pv >= 0.5).astype(int), average="macro"),
                      "train_macro_f1": f1_score(ytr, (pt >= 0.5).astype(int), average="macro")})
    ntree = pd.DataFrame(ntree)
    save_table(ntree, "q4_rf_ntrees")

    # (2) max_features: tree correlation vs individual strength vs ensemble
    mf_rows = []
    for mf in [1, 0.02, "sqrt", 0.2, 0.5, 1.0]:
        rf = forest(max_features=mf, n_estimators=300)
        rho, indiv = tree_corr(rf)
        pv = rf.predict_proba(Zva)[:, 1]
        mf_rows.append({"max_features": str(mf), "mean_tree_corr": rho, "mean_single_tree_val_auc": indiv,
                        "forest_val_auc": roc_auc_score(yva, pv), "forest_oob_auc": roc_auc_score(ytr, rf.oob_decision_function_[:, 1]),
                        "forest_train_auc": roc_auc_score(ytr, rf.predict_proba(Ztr)[:, 1]),
                        "forest_val_macro_f1": f1_score(yva, rf.predict(Zva), average="macro")})
    mf = pd.DataFrame(mf_rows)
    save_table(mf, "q4_rf_max_features")
    print(mf.round(3).to_string())

    # (3) max_depth
    dp_rows = []
    for md in [2, 4, 6, 8, 12, 16, None]:
        rf = forest(max_depth=md, min_samples_leaf=1)
        dp_rows.append({"max_depth": str(md), "train_auc": roc_auc_score(ytr, rf.predict_proba(Ztr)[:, 1]),
                        "oob_auc": roc_auc_score(ytr, rf.oob_decision_function_[:, 1]),
                        "val_auc": roc_auc_score(yva, rf.predict_proba(Zva)[:, 1]),
                        "train_macro_f1": f1_score(ytr, rf.predict(Ztr), average="macro"),
                        "val_macro_f1": f1_score(yva, rf.predict(Zva), average="macro")})
    dp = pd.DataFrame(dp_rows)
    save_table(dp, "q4_rf_depth")
    print(dp.round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    a = axes[0]
    a.plot(ntree.n_trees, ntree.train_roc_auc, color=C[0], ls=":", label="train ROC-AUC")
    a.plot(ntree.n_trees, ntree.val_roc_auc, color=C[0], marker="o", ms=3, label="val ROC-AUC")
    a.plot(ntree.n_trees, ntree.val_macro_f1, color=C[1], marker="o", ms=3, label="val Macro-F1")
    a.set(xscale="log", xlabel="number of trees", title="RF: ensemble size")
    a.legend(fontsize=7)
    a = axes[1]
    x = np.arange(len(dp))
    a.plot(x, dp.train_auc, color=C[0], ls=":", label="train AUC")
    a.plot(x, dp.oob_auc, color=C[2], marker="o", ms=3, label="OOB AUC")
    a.plot(x, dp.val_auc, color=C[0], marker="o", ms=3, label="val AUC")
    a.plot(x, dp.val_macro_f1, color=C[1], marker="s", ms=3, label="val Macro-F1")
    a.set_xticks(x, dp.max_depth)
    a.set(xlabel="max_depth (min_samples_leaf=1)", title="RF: tree depth")
    a.legend(fontsize=7)
    a = axes[2]
    x = np.arange(len(mf))
    a.plot(x, mf.mean_tree_corr, color=C[6], marker="o", ms=3, label="mean pairwise tree correlation")
    a.plot(x, mf.mean_single_tree_val_auc, color=C[3], marker="o", ms=3, label="single-tree val AUC")
    a.plot(x, mf.forest_val_auc, color=C[0], marker="o", ms=3, label="forest val AUC")
    a.set_xticks(x, mf.max_features)
    a.set(xlabel="max_features", title="RF: decorrelation by feature subsampling")
    a.legend(fontsize=7)
    savefig(fig, "q4_rf_studies")


# ------------------------------------------------------------------------
def boosting_curves(d, searches):
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    rows = []
    for ax, nm in zip(axes, ["AdaBoost", "Gradient Boosting"]):
        gs, _, _, weighted = searches[nm]
        best = gs.best_estimator_
        pre = clone(best["pre"]).fit(Xtr)
        Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
        sw = compute_sample_weight("balanced", ytr) if weighted else None
        for i, lr in enumerate([0.01, 0.1, 1.0] if nm == "AdaBoost" else [0.01, 0.05, 0.2]):
            clf = clone(best["clf"]).set_params(n_estimators=600, learning_rate=lr).fit(Ztr, ytr, sample_weight=sw)
            va = [roc_auc_score(yva, p[:, 1]) for p in clf.staged_predict_proba(Zva)]
            tr = [roc_auc_score(ytr, p[:, 1]) for p in clf.staged_predict_proba(Ztr)]
            vf = [f1_score(yva, p, average="macro") for p in clf.staged_predict(Zva)]
            n = np.arange(1, len(va) + 1)
            ax.plot(n, va, color=C[i], lw=1.6, label=f"lr={lr} val")
            ax.plot(n, tr, color=C[i], lw=1, ls=":", label=f"lr={lr} train")
            for k in [10, 25, 50, 100, 200, 400, 600]:
                rows.append({"model": nm, "learning_rate": lr, "n_estimators": k, "train_auc": tr[k - 1],
                             "val_auc": va[k - 1], "val_macro_f1": vf[k - 1]})
        ax.set(xscale="log", xlabel="number of boosting stages", title=f"{nm} ({'balanced weights' if weighted else 'unweighted'})")
        ax.set_ylim(0.75, 1.0)
        ax.legend(fontsize=6.5, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes[0].set_ylabel("ROC-AUC")
    savefig(fig, "q4_boosting_curves")
    save_table(pd.DataFrame(rows), "q4_boosting_curves")


# ------------------------------------------------------------------------
def source_col(name, inputs):
    if name.startswith("missingindicator_"):
        return name[len("missingindicator_"):]
    return name if name in inputs else name.rsplit("_", 1)[0]


def importance(d, fitted):
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    inputs = d["inputs"]
    imp_rows = []
    perm = {}
    for nm in ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]:
        m = fitted[nm]
        names = m["pre"].get_feature_names_out()
        builtin = pd.Series(m["clf"].feature_importances_, index=[source_col(n, inputs) for n in names]).groupby(level=0).sum()
        pi = permutation_importance(m, Xva, yva, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=-1)
        pi = pd.Series(pi.importances_mean, index=Xva.columns)
        perm[nm] = pi
        both = pd.DataFrame({"builtin": builtin, "perm_val_auc_drop": pi}).fillna(0)
        rho = spearmanr(both.builtin, both.perm_val_auc_drop).statistic
        top10b = set(both.builtin.nlargest(10).index)
        top10p = set(both.perm_val_auc_drop.nlargest(10).index)
        imp_rows.append({"model": nm, "spearman_builtin_vs_perm": rho, "top10_overlap": len(top10b & top10p),
                         "n_features_perm_le_0": int((both.perm_val_auc_drop <= 0).sum())})
        both.sort_values("builtin", ascending=False).to_csv(f"../results/tables/q4_importance_{nm.replace(' ', '_')}.csv")
    agree = pd.DataFrame(imp_rows)
    save_table(agree, "q4_importance_agreement")
    print(agree.round(3).to_string())

    # figure: RF and GB top-12 built-in vs permutation
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, nm in zip(axes, ["Random Forest", "Gradient Boosting"]):
        b = pd.read_csv(f"../results/tables/q4_importance_{nm.replace(' ', '_')}.csv", index_col=0)
        top = b.builtin.nlargest(12).index.union(b.perm_val_auc_drop.nlargest(12).index)
        b = b.loc[top].sort_values("perm_val_auc_drop")
        yy = np.arange(len(b))
        ax.barh(yy + 0.2, b.builtin / b.builtin.max(), 0.38, color=C[0], label="built-in impurity importance (train)")
        ax.barh(yy - 0.2, b.perm_val_auc_drop / b.perm_val_auc_drop.max(), 0.38, color=C[1],
                label="permutation importance (val ROC-AUC drop)")
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_yticks(yy, b.index, fontsize=6.5)
        ax.set(xlabel="relative importance (each measure divided by its maximum)", title=nm)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.18)
    savefig(fig, "q4_importance")

    # top-10 table for the report (RF + GB)
    tab = []
    for nm in ["Random Forest", "Gradient Boosting"]:
        b = pd.read_csv(f"../results/tables/q4_importance_{nm.replace(' ', '_')}.csv", index_col=0)
        rb = b.builtin.rank(ascending=False)
        rp = b.perm_val_auc_drop.rank(ascending=False)
        for f in b.perm_val_auc_drop.nlargest(10).index:
            tab.append({"model": nm, "feature": f, "perm_auc_drop": b.loc[f, "perm_val_auc_drop"],
                        "perm_rank": int(rp[f]), "builtin": b.loc[f, "builtin"], "builtin_rank": int(rb[f])})
    save_table(pd.DataFrame(tab), "q4_importance_top10", floatfmt="{:.4f}")

    misleading_cases(d, fitted)


def misleading_cases(d, fitted):
    """Controlled demonstrations of why importance can mislead."""
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    rng = np.random.default_rng(SEED)
    rows = []
    # (1) impurity bias toward high-cardinality noise: add pure-noise columns
    Xtr_n, Xva_n = Xtr.copy(), Xva.copy()
    for X in (Xtr_n, Xva_n):
        X["NOISE_continuous"] = rng.standard_normal(len(X))
        X["NOISE_binary"] = rng.integers(0, 2, len(X))
    rfm = fitted["Random Forest"]
    m = Pipeline([("pre", prep_tree(d["cont"] + ["NOISE_continuous"], d["ord"], d["bin"] + ["NOISE_binary"])),
                  ("clf", clone(rfm["clf"]))]).fit(Xtr_n, ytr)
    names = m["pre"].get_feature_names_out()
    bi = pd.Series(m["clf"].feature_importances_, index=names)
    rank = bi.rank(ascending=False)
    pv = permutation_importance(m, Xva_n, yva, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=-1)
    pv = pd.Series(pv.importances_mean, index=Xva_n.columns)
    pt = permutation_importance(m, Xtr_n, ytr, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    pt = pd.Series(pt.importances_mean, index=Xtr_n.columns)
    for f in ["NOISE_continuous", "NOISE_binary"]:
        rows.append({"case": "pure-noise feature (RF)", "feature": f, "builtin_importance": bi[f],
                     "builtin_rank_of_" + str(len(bi)): int(rank[f]), "perm_auc_drop_train": pt[f], "perm_auc_drop_val": pv[f]})
    # (2) correlated / redundant predictors share importance: individual vs joint permutation
    m = fitted["Random Forest"]
    base = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])

    def joint_drop(cols, reps=30):
        out = []
        for r in range(reps):
            Xp = Xva.copy()
            perm_idx = np.random.default_rng(SEED + r).permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm_idx]
            out.append(base - roc_auc_score(yva, m.predict_proba(Xp)[:, 1]))
        return float(np.mean(out))

    for group in [["S_AD_ORIT", "D_AD_ORIT"], ["K_BLOOD", "GIPO_K"], ["ALT_BLOOD", "AST_BLOOD"]]:
        ind = {c: joint_drop([c]) for c in group}
        rows.append({"case": "correlated group (RF): individual vs joint permutation",
                     "feature": " + ".join(group),
                     "builtin_importance": np.nan,
                     "perm_auc_drop_val": joint_drop(group),
                     "individual_drops": ", ".join(f"{k}: {v:.4f}" for k, v in ind.items()),
                     "corr_on_train": float(Xtr[group].corr().iloc[0, 1])})
    M = pd.DataFrame(rows)
    save_table(M, "q4_importance_misleading", floatfmt="{:.4f}")
    print(M.to_string())


if __name__ == "__main__":
    main()
