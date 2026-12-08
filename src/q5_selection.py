"""Question 5 - robustness, statistical comparison, multi-criteria selection,
and the single final test-set evaluation.

Order of operations (enforced by the code):
  1. development analyses on TRAIN (repeated CV) and VALIDATION only;
  2. write results/frozen_config.json (models, thresholds, selection rule);
  3. only then load the TEST partition, evaluate every frozen candidate once.
"""
import hashlib
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.utils.class_weight import compute_sample_weight

from common import (C, CLASS_NAMES, GREY, MOD, RES, SEED, Timer, load_irt,
                    load_json, load_mi, save_json, save_table, savefig, scores)

CANDIDATES = {   # name -> (model file, family type)
    "Logistic Regression": ("q2_Logistic_Regression.joblib", "linear / probabilistic"),
    "Bernoulli NB": ("q2_Bernoulli_NB.joblib", "probabilistic"),
    "k-NN": ("q2_k-NN.joblib", "instance-based"),
    "Decision Tree": ("q4_Decision_Tree.joblib", "single tree"),
    "Random Forest": ("q4_Random_Forest.joblib", "bagging ensemble"),
    "AdaBoost": ("q4_AdaBoost.joblib", "boosting ensemble"),
    "Gradient Boosting": ("q4_Gradient_Boosting.joblib", "boosting ensemble"),
}
# Expert ordinal scores (1-5, higher = better), justified in the report.
INTERPRETABILITY = {"Logistic Regression": 5, "Bernoulli NB": 4, "k-NN": 2, "Decision Tree": 4,
                    "Random Forest": 2, "AdaBoost": 2, "Gradient Boosting": 1}
IMPL_SIMPLICITY = {"Logistic Regression": 5, "Bernoulli NB": 4, "k-NN": 4, "Decision Tree": 4,
                   "Random Forest": 3, "AdaBoost": 2, "Gradient Boosting": 2}
BASE_W = {"performance": 0.35, "robustness": 0.20, "stability": 0.10, "interpretability": 0.15,
          "train_cost": 0.05, "inference_cost": 0.05, "simplicity": 0.10}


def weighted_flag(name):
    q4 = load_json("q4_best.json")
    return bool(q4.get(name, {}).get("sample_weight_balanced", False))


def load_models():
    return {n: joblib.load(MOD / f) for n, (f, _) in CANDIDATES.items()}


def fit_kw(name, y):
    return {"clf__sample_weight": compute_sample_weight("balanced", y)} if weighted_flag(name) else {}


# ==========================================================================
# a) repeated cross-validation of frozen configurations
# ==========================================================================
def cv_compare(d, models):
    Xtr, ytr = d["X_train"], d["y_train"]
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    rows, folds = [], []
    for n, m in models.items():
        with Timer() as t:
            r = cross_validate(clone(m), Xtr, ytr, cv=rcv, n_jobs=-1, params=fit_kw(n, ytr),
                               scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision",
                                        "accuracy": "accuracy"})
        row = {"model": n, "family": CANDIDATES[n][1]}
        for k in ("macro_f1", "roc_auc", "pr_auc", "accuracy"):
            row[f"{k}_mean"] = r[f"test_{k}"].mean()
            row[f"{k}_sd"] = r[f"test_{k}"].std(ddof=1)
        row["cv_s"] = t.s
        rows.append(row)
        folds.append(pd.DataFrame({"model": n, "fold": range(25), "macro_f1": r["test_macro_f1"], "roc_auc": r["test_roc_auc"]}))
        print(f"{n:20s} F1 {row['macro_f1_mean']:.3f}±{row['macro_f1_sd']:.3f}  AUC {row['roc_auc_mean']:.3f}±{row['roc_auc_sd']:.3f}")
    T = pd.DataFrame(rows)
    save_table(T, "q5_cv_compare")
    F = pd.concat(folds)
    F.to_csv(RES / "tables" / "q5_cv_folds.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, met in zip(axes, ["macro_f1", "roc_auc"]):
        data = [F[F.model == n][met].to_numpy() for n in models]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "#191919"})
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(C[0] if i < 3 else C[2])
            b.set_alpha(0.75)
        ax.set_xticks(range(1, len(models) + 1), [n.replace(" ", "\n") for n in models], fontsize=7)
        ax.set_title(f"{'Macro-F1' if met == 'macro_f1' else 'ROC-AUC'} over 5x5 repeated stratified CV (train)")
    savefig(fig, "q5_cv_boxplot")

    # OOF predictions (single 5-fold) for the second bootstrap
    oof = {"y": ytr}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for n, m in models.items():
        oof[n] = cross_val_predict(clone(m), Xtr, ytr, cv=cv, method="predict_proba", params=fit_kw(n, ytr), n_jobs=-1)[:, 1]
    pd.DataFrame(oof).to_csv(RES / "preds_oof_train.csv", index=False)
    return T


# ==========================================================================
# b) robustness to missing features (and, secondarily, measurement noise)
# ==========================================================================
def robustness(d, models):
    Xva, yva = d["X_val"], d["y_val"]
    sev = [0.0, 0.1, 0.2, 0.3, 0.5]
    R = 10   # repetitions per severity; identical masks for every model
    rows = []
    cont = d["cont"]
    sd = d["X_train"][cont].std()
    for s in sev:
        for r in range(R):
            rng = np.random.default_rng(SEED * 1000 + int(s * 100) * 10 + r)
            # Scenario A: MCAR missing values in all inputs (unavailable tests / unrecorded history)
            mask = rng.random(Xva.shape) < s
            XA = Xva.mask(mask)
            # Scenario B: Gaussian measurement noise on continuous inputs, sd = s * 2 * training sd
            XB = Xva.copy()
            XB[cont] = XB[cont] + rng.standard_normal((len(XB), len(cont))) * (2 * s) * sd.to_numpy()
            for n, m in models.items():
                for scen, X in (("missing", XA), ("noise", XB)):
                    p = m.predict_proba(X)[:, 1]
                    rows.append({"scenario": scen, "severity": s, "rep": r, "model": n,
                                 "macro_f1": f1_score(yva, (p >= 0.5).astype(int), average="macro"),
                                 "roc_auc": roc_auc_score(yva, p)})
            if s == 0.0:
                break   # severity 0 is deterministic
    Rb = pd.DataFrame(rows)
    agg = Rb.groupby(["scenario", "model", "severity"]).agg(macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                                                             roc_auc=("roc_auc", "mean")).reset_index()
    save_table(agg, "q5_robustness")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, scen, xl in [(axes[0], "missing", "share of input cells set to missing (MCAR)"),
                         (axes[1], "noise", "noise sd on continuous inputs (x training sd / 2)")]:
        for i, n in enumerate(models):
            a = agg[(agg.scenario == scen) & (agg.model == n)]
            ax.plot(a.severity, a.macro_f1, marker="o", ms=3.5, color=C[i], lw=1.6, label=n)
            ax.fill_between(a.severity, a.macro_f1 - a.macro_f1_sd.fillna(0), a.macro_f1 + a.macro_f1_sd.fillna(0),
                            color=C[i], alpha=0.12, lw=0)
        ax.set(xlabel=xl, title=f"Validation Macro-F1 under {'missing features' if scen == 'missing' else 'measurement noise'}")
    axes[0].set_ylabel("Macro-F1 (mean of 10 corruptions)")
    axes[1].legend(fontsize=7, loc="lower left")
    savefig(fig, "q5_robustness")
    # robustness score: mean Macro-F1 over severities 0.1-0.5, relative to clean
    rs = {}
    for n in models:
        a = agg[(agg.scenario == "missing") & (agg.model == n)].set_index("severity").macro_f1
        rs[n] = {"clean": a[0.0], "mean_corrupted": a[a.index > 0].mean(), "retention": a[a.index > 0].mean() / a[0.0],
                 "at_30pct": a[0.3]}
    rs = pd.DataFrame(rs).T.reset_index(names="model")
    save_table(rs, "q5_robustness_summary")
    print(rs.round(3).to_string())
    return rs


# ==========================================================================
# c) paired bootstrap
# ==========================================================================
def paired_bootstrap(y, pa, pb, B=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    ya, yb = (pa >= 0.5).astype(int), (pb >= 0.5).astype(int)
    dF, dA = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        dF.append(f1_score(y[i], ya[i], average="macro") - f1_score(y[i], yb[i], average="macro"))
        dA.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    dF, dA = np.array(dF), np.array(dA)
    obsF = f1_score(y, ya, average="macro") - f1_score(y, yb, average="macro")
    obsA = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    return [{"metric": "Macro-F1", "observed_diff": obsF, "ci_low": np.percentile(dF, 2.5), "ci_high": np.percentile(dF, 97.5),
             "share_diff_gt_0": (dF > 0).mean(), "B_valid": len(dF)},
            {"metric": "ROC-AUC", "observed_diff": obsA, "ci_low": np.percentile(dA, 2.5), "ci_high": np.percentile(dA, 97.5),
             "share_diff_gt_0": (dA > 0).mean(), "B_valid": len(dA)}], dF, dA


def bootstrap_study(d, models, cvT):
    Xva, yva = d["X_val"], d["y_val"]
    pv = {n: m.predict_proba(Xva)[:, 1] for n, m in models.items()}
    val_f1 = {n: f1_score(yva, (p >= 0.5).astype(int), average="macro") for n, p in pv.items()}
    order = sorted(val_f1, key=val_f1.get, reverse=True)
    best_ens = max([n for n in models if CANDIDATES[n][1].endswith("ensemble")], key=val_f1.get)
    pairs = [(order[0], order[1])]
    if ("Logistic Regression", best_ens) not in pairs and (best_ens, "Logistic Regression") not in pairs:
        pairs.append(("Logistic Regression", best_ens))
    oof = pd.read_csv(RES / "preds_oof_train.csv")
    rows, dists = [], {}
    for a, b in pairs:
        for src, y, pa, pb in [("validation (n=340)", yva, pv[a], pv[b]),
                               ("OOF train (n=1020)", oof.y.to_numpy(), oof[a].to_numpy(), oof[b].to_numpy())]:
            res, dF, dA = paired_bootstrap(y, pa, pb)
            for r in res:
                rows.append({"A": a, "B": b, "source": src, **r})
            dists[(a, b, src)] = (dF, dA)
    T = pd.DataFrame(rows)
    T["sampling_unit"] = "patient (row), resampled with replacement, same indices for A and B"
    T["B_requested"] = 5000
    save_table(T, "q5_bootstrap")
    print(T.round(4).to_string())
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 3), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        for i, src in enumerate(["validation (n=340)", "OOF train (n=1020)"]):
            dF, _ = dists[(a, b, src)]
            ax.hist(dF, bins=60, color=C[i * 2], alpha=0.6, label=src, edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=GREY, ls="--", lw=1)
        ax.set(xlabel=f"Macro-F1({a}) - Macro-F1({b})", ylabel="bootstrap replicates", title=f"Paired bootstrap, B=5000")
        ax.legend(fontsize=7)
    savefig(fig, "q5_bootstrap")
    return pv, val_f1


# ==========================================================================
# d) multi-criteria selection
# ==========================================================================
def mcda(d, models, cvT, rs, val_f1):
    Xtr, ytr, Xva = d["X_train"], d["y_train"], d["X_val"]
    q4c = pd.read_csv(RES / "tables" / "q4_comparison.csv").set_index("model")
    raw = []
    for n, m in models.items():
        ft = []
        for _ in range(3):
            with Timer() as t:
                clone(m).fit(Xtr, ytr, **fit_kw(n, ytr))
            ft.append(t.s)
        it = []
        for _ in range(5):
            with Timer() as t:
                m.predict_proba(Xva)
            it.append(t.s)
        cv = cvT.set_index("model").loc[n]
        raw.append({"model": n, "val_macro_f1": val_f1[n], "cv_macro_f1": cv.macro_f1_mean, "cv_pr_auc": cv.pr_auc_mean,
                    "robust_mean_corrupted_f1": rs.set_index("model").loc[n, "mean_corrupted"],
                    "cv_f1_sd": cv.macro_f1_sd, "interpretability_1to5": INTERPRETABILITY[n],
                    "fit_s": np.median(ft), "infer_ms_per_1000": 1000 * np.median(it) / len(Xva) * 1000,
                    "simplicity_1to5": IMPL_SIMPLICITY[n]})
    Rw = pd.DataFrame(raw).set_index("model")

    def mm(s, higher=True):
        s = s.astype(float)
        v = (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0 + 1
        return v if higher else 1 - v

    U = pd.DataFrame({
        "performance": mm(0.5 * Rw.val_macro_f1 + 0.5 * Rw.cv_macro_f1),
        "robustness": mm(Rw.robust_mean_corrupted_f1),
        "stability": mm(Rw.cv_f1_sd, higher=False),
        "interpretability": mm(Rw.interpretability_1to5),
        "train_cost": mm(np.log10(Rw.fit_s), higher=False),
        "inference_cost": mm(np.log10(Rw.infer_ms_per_1000), higher=False),
        "simplicity": mm(Rw.simplicity_1to5),
    })
    w = pd.Series(BASE_W)
    U["score"] = U[w.index] @ w
    U = U.sort_values("score", ascending=False)
    winner = U.index[0]
    table = Rw.join(U).sort_values("score", ascending=False).reset_index()
    save_table(table, "q5_mcda")
    save_table(pd.DataFrame({"criterion": w.index, "weight": w.values}), "q5_mcda_weights")
    print(table.round(3).to_string())

    # sensitivity 1: one-at-a-time (each weight x0, x0.5, x2, x3, renormalised)
    oat = []
    for k in w.index:
        for f in [0, 0.5, 2, 3]:
            w2 = w.copy()
            w2[k] *= f
            w2 /= w2.sum()
            sc = U[w.index] @ w2
            oat.append({"criterion": k, "factor": f, "winner": sc.idxmax(), "runner_up": sc.nlargest(2).index[1],
                        "margin": sc.nlargest(2).iloc[0] - sc.nlargest(2).iloc[1]})
    for k in w.index:   # extreme case: only one criterion counts
        sc = U[k]
        oat.append({"criterion": k, "factor": np.inf, "winner": sc.idxmax(), "runner_up": sc.nlargest(2).index[1],
                    "margin": sc.nlargest(2).iloc[0] - sc.nlargest(2).iloc[1]})
    oat = pd.DataFrame(oat)
    save_table(oat, "q5_mcda_oat")
    # sensitivity 2: random weights (Dirichlet around baseline, and uninformative)
    rng = np.random.default_rng(SEED)
    sens = []
    for label, alpha in [("Dirichlet around baseline (conc. 20)", 20 * w.values), ("uniform Dirichlet(1,...,1)", np.ones(len(w))),
                         ("performance >= 0.5 (uniform otherwise)", None)]:
        wins = pd.Series(0, index=U.index)
        for _ in range(10000):
            if alpha is None:   # performance fixed at 0.5, the other six share 0.5 at random
                ww = np.r_[0.5, rng.dirichlet(np.ones(len(w) - 1)) * 0.5]
            else:
                ww = rng.dirichlet(alpha)
            wins[U.index[int(np.argmax(U[w.index].to_numpy() @ ww))]] += 1
        for n_, c in wins.items():
            sens.append({"weighting": label, "model": n_, "win_share": c / 10000})
    S = pd.DataFrame(sens).pivot(index="model", columns="weighting", values="win_share").reset_index()
    save_table(S, "q5_mcda_sensitivity")
    print(oat.to_string())
    print(S.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 3))
    Sp = S.set_index("model")
    x = np.arange(len(Sp))
    for i, col in enumerate(Sp.columns):
        ax.bar(x + (i - 1) * 0.27, Sp[col], 0.26, color=C[i], label=col)
    ax.set_xticks(x, [m.replace(" ", "\n") for m in Sp.index], fontsize=7)
    ax.set(ylabel="share of 10,000 weight draws won", title="MCDA weight sensitivity")
    ax.legend(fontsize=6.5)
    savefig(fig, "q5_mcda_sensitivity")
    return winner, U


# ==========================================================================
# e) freeze, then single final test evaluation
# ==========================================================================
def freeze(winner, U):
    cfg = {"seed": SEED, "selection_rule": "highest weighted MCDA score with baseline weights "
                                           f"{BASE_W}; decision threshold 0.5 for every model",
           "selected_model": winner, "mcda_ranking": list(U.index),
           "candidates": {n: {"file": f, "sha256": hashlib.sha256((MOD / f).read_bytes()).hexdigest()[:16]}
                          for n, (f, _) in CANDIDATES.items()},
           "q2_best": load_json("q2_best.json"), "q4_best": load_json("q4_best.json"),
           "regression_models_file": "q3_models.joblib"}
    save_json(cfg, "frozen_config.json")
    print("FROZEN. selected:", winner)


def final_test():
    cfg = load_json("frozen_config.json")
    d = load_mi(include_test=True)
    Xte, yte = d["X_test"], d["y_test"]
    rows, pcls = [], []
    rng = np.random.default_rng(SEED)
    from sklearn.dummy import DummyClassifier
    models = {"Majority dummy": DummyClassifier(strategy="most_frequent").fit(d["X_train"], d["y_train"])}
    for n, info in cfg["candidates"].items():
        assert hashlib.sha256((MOD / info["file"]).read_bytes()).hexdigest()[:16] == info["sha256"], "model changed after freezing"
        models[n] = joblib.load(MOD / info["file"])
    boot_idx = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    for n, m in models.items():
        p = m.predict_proba(Xte)[:, 1]
        yh = (p >= 0.5).astype(int)
        s = scores(yte, yh, p)
        cm = confusion_matrix(yte, yh)
        bf = [f1_score(yte[i], yh[i], average="macro") for i in boot_idx]
        rows.append({"model": n, "selected": "YES" if n == cfg["selected_model"] else "", **s,
                     "recall_died": cm[1, 1] / cm[1].sum(), "FN": cm[1, 0], "FP": cm[0, 1],
                     "macro_f1_ci_low": np.percentile(bf, 2.5), "macro_f1_ci_high": np.percentile(bf, 97.5)})
        P, Rr, F, N = precision_recall_fscore_support(yte, yh, zero_division=0)
        for k, cn in enumerate(CLASS_NAMES):
            pcls.append({"model": n, "class": cn, "support": N[k], "precision": P[k], "recall": Rr[k], "f1": F[k]})
    T = pd.DataFrame(rows)
    save_table(T, "q5_final_test")
    save_table(pd.DataFrame(pcls), "q5_final_test_perclass")
    print(T.round(3).to_string())

    # secondary (reported, never used for selection): refit frozen configs on train+val
    Xtv = pd.concat([d["X_train"], d["X_val"]], ignore_index=True)
    ytv = np.r_[d["y_train"], d["y_val"]]
    sec = []
    for n, m in models.items():
        if n == "Majority dummy":
            continue
        mm_ = clone(m).fit(Xtv, ytv, **fit_kw(n, ytv))
        p = mm_.predict_proba(Xte)[:, 1]
        sec.append({"model": n, **scores(yte, (p >= 0.5).astype(int), p)})
    save_table(pd.DataFrame(sec), "q5_final_test_refit_trainval")

    # regression: frozen Q3 models, one evaluation on the test split
    r = load_irt(include_test=True)
    fitted = joblib.load(MOD / cfg["regression_models_file"])
    reg = []
    for n, m in fitted.items():
        pr = m.predict(r["X_test"])
        reg.append({"model": n, "MAE_C": mean_absolute_error(r["y_test"], pr), "RMSE_C": root_mean_squared_error(r["y_test"], pr),
                    "R2": r2_score(r["y_test"], pr)})
    save_table(pd.DataFrame(reg), "q3_final_test")
    print(pd.DataFrame(reg).round(3).to_string())


if __name__ == "__main__":
    d = load_mi()          # train + validation only
    models = load_models()
    cvT = cv_compare(d, models)
    rs = robustness(d, models)
    pv, val_f1 = bootstrap_study(d, models, cvT)
    winner, U = mcda(d, models, cvT, rs, val_f1)
    import sys
    if "--dev" in sys.argv:   # development run: stop before freezing / touching test
        print("DEV RUN: stopped before freeze; test partition not loaded.")
        sys.exit(0)
    freeze(winner, U)
    final_test()           # the only place the test partition is loaded
