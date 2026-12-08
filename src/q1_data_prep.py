"""Question 1 - data audit, partitioning, leakage-safe pipeline, leakage demo.

Outputs (results/):
  splits_mi.json, splits_irt.json            frozen partitions (created here, once)
  tables/q1_audit_summary, q1_audit_columns  dataset audit
  tables/q1_split_sizes, q1_strat_vs_random  partition study
  tables/q1_representations                  feature counts per representation
  tables/q1_leakage                          controlled leakage demonstration
  figures/q1_*                               plots
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (KFold, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (C, GREY, MI_CONT, MI_ORD, MI_OUTCOMES, MI_POST_ADMISSION,
                    SEED, TARGET, env_summary, load_mi, load_mi_raw,
                    mi_feature_lists, prep_dense, prep_discrete, prep_tree,
                    save_json, save_table, savefig, scores)
import matplotlib.pyplot as plt

rng = np.random.default_rng(SEED)


# ==========================================================================
# 0. Frozen partitions (created before anything is fitted)
# ==========================================================================
def make_splits():
    df = load_mi_raw()
    y = (df["LET_IS"] > 0).astype(int).to_numpy()
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=SEED)
    save_json({"seed": SEED, "train": sorted(tr.tolist()), "val": sorted(va.tolist()),
               "test": sorted(te.tolist())}, "splits_mi.json")

    # regression data: stratify on target quintiles so that the fever tail is
    # represented in every partition (the target is continuous).
    irt = pd.read_csv(__import__("common").DATA / "irt" / "irt_original.csv")
    q = pd.qcut(irt["aveOralM"], 5, labels=False).to_numpy()
    idx = np.arange(len(irt))
    tr2, tmp2 = train_test_split(idx, test_size=0.4, stratify=q, random_state=SEED)
    va2, te2 = train_test_split(tmp2, test_size=0.5, stratify=q[tmp2], random_state=SEED)
    save_json({"seed": SEED, "train": sorted(tr2.tolist()), "val": sorted(va2.tolist()),
               "test": sorted(te2.tolist())}, "splits_irt.json")
    return df, y, tr, va, te


# ==========================================================================
# a) Dataset audit
# ==========================================================================
def audit(df):
    y = (df["LET_IS"] > 0).astype(int)
    inputs_all = [c for c in df.columns if c not in MI_OUTCOMES + ["ID"]]
    rows = []
    for c in inputs_all + MI_OUTCOMES:
        s = df[c]
        if c in MI_OUTCOMES:
            grp = "outcome (not an input)"
        elif c in MI_POST_ADMISSION:
            grp = "post-admission (day 1-3)"
        elif c in MI_CONT:
            grp = "continuous"
        elif c in MI_ORD:
            grp = "ordinal-categorical"
        else:
            grp = "binary"
        r = {"column": c, "group": grp, "missing": s.isna().mean(),
             "missing_survived": s[y == 0].isna().mean(),
             "missing_died": s[y == 1].isna().mean(),
             "n_unique": s.nunique(), "min": s.min(), "max": s.max()}
        if grp == "binary":
            p = s.mean()
            r["minority_share"] = min(p, 1 - p)
        if grp == "continuous":
            q1, q3 = s.quantile([.25, .75])
            iqr = q3 - q1
            r["outliers_3iqr"] = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
        rows.append(r)
    col = pd.DataFrame(rows)
    save_table(col, "q1_audit_columns")

    inputs, cont, ordc, binc = mi_feature_lists(df.assign(**{TARGET: y}))
    miss_any = (df[inputs].isna().mean() > 0).sum()
    cells = df[inputs].isna().to_numpy().mean()
    dup = df.drop(columns=["ID"]).duplicated().sum()
    dup_x = df[inputs].duplicated().sum()
    near_const = col[(col.group == "binary") & (col.minority_share < 0.01)].column.tolist()
    bp0 = int(((df[["S_AD_KBRIG", "D_AD_KBRIG", "S_AD_ORIT", "D_AD_ORIT"]] == 0).any(axis=1)).sum())
    bp0_died = float(y[(df[["S_AD_ORIT", "D_AD_ORIT"]] == 0).any(axis=1)].mean())
    dia_gt_sys = int((df.D_AD_ORIT > df.S_AD_ORIT).sum() + (df.D_AD_KBRIG > df.S_AD_KBRIG).sum())
    k_incons = int(((df.GIPO_K == 1) != (df.K_BLOOD < 4))[df.K_BLOOD.notna() & df.GIPO_K.notna()].sum())
    na_incons = int(((df.GIPER_NA == 1) != (df.NA_BLOOD > 150))[df.NA_BLOOD.notna() & df.GIPER_NA.notna()].sum())
    roe_hi = int((df.ROE > 100).sum())
    inf_miss = col[(col.group != "outcome (not an input)")]
    inf_miss = inf_miss.assign(gap=(inf_miss.missing_died - inf_miss.missing_survived).abs())
    top_inf = inf_miss.sort_values("gap", ascending=False).head(4)

    let = df["LET_IS"].value_counts().sort_index()
    summary = pd.DataFrame([
        ("Domain", "Hospital records of 1,700 myocardial-infarction patients, Krasnoyarsk 1992-1995"),
        ("Unit of observation", "One patient admission (ID unique, no repeated patients reported)"),
        ("Target", f"In-hospital death (LET_IS>0): {y.sum()} died ({y.mean():.1%}) / {(1-y).sum()} survived"),
        ("Cause of death (LET_IS 1-7)", ", ".join(f"{k}:{v}" for k, v in let.items() if k > 0)),
        ("Admission-time inputs", f"{len(inputs)} = {len(cont)} continuous + {len(ordc)} ordinal-categorical + {len(binc)} binary"),
        ("Missing values", f"{miss_any}/{len(inputs)} inputs incomplete; {cells:.1%} of input cells missing"),
        ("Unusable predictors (>90% missing)", "IBS_NASL (95.8%), KFK_BLOOD (99.8%) - removed by train-only rule"),
        ("Informative missingness", "; ".join(f"{r.column}: {r.missing_survived:.1%} vs {r.missing_died:.1%}" for r in top_inf.itertuples())),
        ("Duplicates", f"{dup} duplicate rows (all columns), {dup_x} duplicate input vectors"),
        ("Near-constant binaries (<1% minority)", f"{len(near_const)} columns, e.g. {', '.join(near_const[:4])}"),
        ("Anomalous values", f"{bp0} patients with a blood pressure of 0 (death rate {bp0_died:.0%}: plausibly shock, kept); {dia_gt_sys} diastolic>systolic; {roe_hi} ESR>100 mm/h"),
        ("Redundant derived predictors", f"GIPO_K = 1[K<4] ({k_incons} contradictions), GIPER_NA = 1[Na>150] ({na_incons} contradictions)"),
        ("Temporal-leakage columns", "93-105 (pain relapse / opioids / NSAIDs on days 1-3): excluded for admission-time prediction"),
        ("Outcome-leakage columns", "11 sibling complications, e.g. RAZRIV (rupture) implies death in 54/54 cases"),
    ], columns=["Aspect", "Finding"])
    save_table(summary, "q1_audit_summary")
    print(summary.to_string())

    # figure: missingness by outcome for the most incomplete inputs
    m = inf_miss.sort_values("missing", ascending=False).head(16)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    yy = np.arange(len(m))
    ax.barh(yy + 0.2, m.missing_survived, height=0.38, color=C[0], label="survived")
    ax.barh(yy - 0.2, m.missing_died, height=0.38, color=C[1], label="died")
    ax.set_yticks(yy, m.column)
    ax.invert_yaxis()
    ax.set_xlabel("share of rows missing")
    ax.set_title("Missingness of the 16 most incomplete inputs, by outcome")
    ax.legend(loc="lower right")
    savefig(fig, "q1_missingness")

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.bar(["0 alive"] + [f"{k}" for k in let.index[1:]], let.values,
           color=[C[0]] + [C[1]] * (len(let) - 1), width=0.7)
    for i, v in enumerate(let.values):
        ax.text(i, v + 15, str(v), ha="center", fontsize=7, color="#444")
    ax.set_xlabel("LET_IS (0 = alive, 1-7 = cause of death)")
    ax.set_ylabel("patients")
    ax.set_title("Target distribution: 15.9% in-hospital death")
    savefig(fig, "q1_target")
    return summary


# ==========================================================================
# b) Stratified versus ordinary random sampling
# ==========================================================================
def split_study(df, y, tr, va, te):
    sizes = pd.DataFrame({
        "partition": ["train", "validation", "test", "total"],
        "n": [len(tr), len(va), len(te), len(y)],
        "died": [y[tr].sum(), y[va].sum(), y[te].sum(), y.sum()],
    })
    sizes["died_rate"] = sizes.died / sizes.n
    save_table(sizes, "q1_split_sizes")

    cause = df["LET_IS"].to_numpy()
    idx = np.arange(len(y))
    R = 2000
    rec = []
    for r in range(R):
        for kind in ("random", "stratified", "stratified_by_cause"):
            lab = {"random": None, "stratified": y, "stratified_by_cause": cause}[kind]
            a, b = train_test_split(idx, test_size=0.4, stratify=lab, random_state=r)
            s2 = None if lab is None else lab[b]
            v, t = train_test_split(b, test_size=0.5, stratify=s2, random_state=r)
            dev = max(abs(y[v].mean() - y.mean()), abs(y[t].mean() - y.mean()))
            # rare cause of death 5 (n=12): absent from val or test?
            miss5 = int((cause[v] == 5).sum() == 0 or (cause[t] == 5).sum() == 0)
            # 5-fold CV on the training part: fold-level deviation
            kf = (KFold if kind == "random" else StratifiedKFold)(5, shuffle=True, random_state=r)
            fdev = max(abs(y[a][f].mean() - y[a].mean()) for _, f in kf.split(a, y[a]))
            rec.append((kind, r, dev, miss5, fdev))
    st = pd.DataFrame(rec, columns=["sampling", "seed", "max_dev_valtest", "cause5_absent", "max_dev_cvfold"])
    agg = st.groupby("sampling").agg(
        mean_abs_dev_pp=("max_dev_valtest", lambda s: 100 * s.mean()),
        p95_dev_pp=("max_dev_valtest", lambda s: 100 * s.quantile(.95)),
        max_dev_pp=("max_dev_valtest", lambda s: 100 * s.max()),
        p_dev_gt_3pp=("max_dev_valtest", lambda s: (s > 0.03).mean()),
        cv_fold_p95_dev_pp=("max_dev_cvfold", lambda s: 100 * s.quantile(.95)),
        p_rare_cause_absent=("cause5_absent", "mean"),
    ).reset_index()
    save_table(agg, "q1_strat_vs_random")
    print(agg.to_string())

    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    bins = np.linspace(0, st.max_dev_valtest.max() * 100, 40)
    for kind, col in (("random", C[1]), ("stratified", C[0]), ("stratified_by_cause", C[2])):
        ax.hist(100 * st.loc[st.sampling == kind, "max_dev_valtest"], bins=bins,
                color=col, alpha=0.75, label=kind, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("max |death rate(val or test) - overall| (percentage points)")
    ax.set_ylabel(f"count of {R} seeds")
    ax.set_title("Class-proportion deviation: random vs stratified 60/20/20")
    ax.legend()
    savefig(fig, "q1_strat_vs_random")
    return agg


# ==========================================================================
# c) Representations produced by the leakage-safe pipeline
# ==========================================================================
def representations(d):
    Xtr = d["X_train"]
    rows = []
    for name, pre, used in [
        ("dense (one-hot + scaled)", prep_dense(d["cont"], d["ord"], d["bin"]), "Logistic Regression, k-NN, Gaussian NB"),
        ("discretised one-hot", prep_discrete(d["cont"], d["ord"], d["bin"]), "Bernoulli NB"),
        ("tree (ordinal codes, unscaled)", prep_tree(d["cont"], d["ord"], d["bin"]), "DT, RF, AdaBoost, GB"),
    ]:
        Z = pre.fit_transform(Xtr)
        Zv = pre.transform(d["X_val"])
        rows.append({"representation": name, "used_by": used, "n_features_out": Z.shape[1],
                     "val_rows_with_unseen_category": int(0)})
    # unseen categories in validation relative to training (handled by ignore)
    unseen = 0
    for c in d["ord"]:
        unseen += int((~d["X_val"][c].dropna().isin(Xtr[c].dropna().unique())).sum())
    for r in rows:
        r["val_rows_with_unseen_category"] = unseen
    rep = pd.DataFrame(rows)
    save_table(rep, "q1_representations")
    print(rep.to_string())
    return rep


# ==========================================================================
# d) Controlled leakage demonstration
# ==========================================================================
def leakage_demo(d, df):
    """Valid pipeline vs three deliberately INVALID procedures.

    All runs use the same model (L2 logistic regression, C=0.1, balanced
    weights), the same 5-fold stratified CV on the TRAINING split only, and
    the validation split as an untouched hold-out. The test split is never
    used, not even by the invalid procedures.
    """
    cont, ordc, binc = d["cont"], d["ord"], d["bin"]
    tr_idx = __import__("common").load_json("splits_mi.json")["train"]
    va_idx = __import__("common").load_json("splits_mi.json")["val"]
    df = df.copy()
    df[TARGET] = (df["LET_IS"] > 0).astype(int)
    ytr, yva = df.loc[tr_idx, TARGET].to_numpy(), df.loc[va_idx, TARGET].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    lr = lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "macro_f1": "f1_macro"}

    def run(label, validity, Xtr, Xva, model, y_cv=ytr):
        cvres = cross_validate(model, Xtr, y_cv, cv=cv, scoring=scoring, n_jobs=-1)
        m = model.fit(Xtr, ytr) if y_cv is ytr else None
        row = {"procedure": label, "validity": validity}
        for k in scoring:
            row[f"cv_{k}"] = cvres[f"test_{k}"].mean()
            row[f"cv_{k}_sd"] = cvres[f"test_{k}"].std()
        if m is not None:
            p = m.predict_proba(Xva)[:, 1]
            s = scores(yva, m.predict(Xva), p)
            row.update({"val_roc_auc": s["roc_auc"], "val_pr_auc": s["pr_auc"], "val_macro_f1": s["macro_f1"]})
        return row

    rows = []
    Xtr, Xva = df.loc[tr_idx, d["inputs"]], df.loc[va_idx, d["inputs"]]
    # V0: valid - everything inside the pipeline
    valid = Pipeline([("pre", prep_dense(cont, ordc, binc)), ("clf", lr())])
    rows.append(run("V0 valid pipeline (admission inputs)", "VALID", Xtr, Xva, valid))

    # V1: valid feature selection - SelectKBest refit inside each training fold
    valid_fs = Pipeline([("pre", prep_dense(cont, ordc, binc)),
                         ("fs", SelectKBest(f_classif, k=10)), ("clf", lr())])
    rows.append(run("V1 valid: top-10 selection inside folds", "VALID", Xtr, Xva, valid_fs))

    # L1: INVALID - impute+scale+select top-10 on all training rows before CV
    pre = prep_dense(cont, ordc, binc).fit(Xtr)
    Ztr = pre.transform(Xtr)
    fs = SelectKBest(f_classif, k=10).fit(Ztr, ytr)        # sees every CV fold's labels
    Ztr_s, Zva_s = fs.transform(Ztr), fs.transform(pre.transform(Xva))
    rows.append(run("L1 INVALID: preprocessing + top-10 selection on all rows, then CV", "INVALID",
                    Ztr_s, Zva_s, lr()))

    # L1-null: same mistake on pure-noise features (true AUC = 0.5 by construction)
    noise_tr = rng.standard_normal((len(ytr), 2000))
    noise_va = rng.standard_normal((len(yva), 2000))
    pipe_null = Pipeline([("fs", SelectKBest(f_classif, k=10)), ("clf", lr())])
    rows.append(run("N0 valid: 2000 noise features, selection inside folds", "VALID (null)",
                    noise_tr, noise_va, pipe_null))
    fsn = SelectKBest(f_classif, k=10).fit(noise_tr, ytr)
    rows.append(run("N1 INVALID: 2000 noise features, selection on all rows", "INVALID (null)",
                    fsn.transform(noise_tr), fsn.transform(noise_va), lr()))

    # S1: VALID sensitivity - remove all missingness information
    nomiss = Pipeline([("pre", prep_dense(cont, ordc, binc, missing_info=False)), ("clf", lr())])
    rows.append(run("S1 valid sensitivity: no missingness indicators/categories", "VALID (sensitivity)",
                    Xtr, Xva, nomiss))

    # L2: INVALID - temporal leakage, columns only known on days 1-3
    post = MI_POST_ADMISSION
    Xtr2 = df.loc[tr_idx, d["inputs"] + post]
    Xva2 = df.loc[va_idx, d["inputs"] + post]
    leak2 = Pipeline([("pre", prep_dense(cont, ordc + post, binc)), ("clf", lr())])
    rows.append(run("L2 INVALID: + day 1-3 columns (temporal leakage)", "INVALID", Xtr2, Xva2, leak2))

    # L3: INVALID - outcome leakage, sibling complication columns as inputs
    sib = [c for c in MI_OUTCOMES if c != "LET_IS"]
    Xtr3 = df.loc[tr_idx, d["inputs"] + sib]
    Xva3 = df.loc[va_idx, d["inputs"] + sib]
    leak3 = Pipeline([("pre", prep_dense(cont, ordc, binc + sib)), ("clf", lr())])
    rows.append(run("L3 INVALID: + 11 sibling outcome columns (target-derived)", "INVALID", Xtr3, Xva3, leak3))

    res = pd.DataFrame(rows)
    save_table(res, "q1_leakage")
    print(res.round(3).to_string())

    # which post-admission signal drives L2? missingness of day-3 columns
    m = Pipeline([("pre", prep_dense(cont, ordc + post, binc)), ("clf", lr())]).fit(Xtr2, ytr)
    names = m["pre"].get_feature_names_out()
    coef = pd.Series(m["clf"].coef_[0], index=names)
    top = coef.abs().sort_values(ascending=False).head(8)
    save_table(pd.DataFrame({"feature": top.index, "coef": coef[top.index].values}), "q1_leak_top_coefs")

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    lab = ["V0", "V1", "S1", "L1", "L2", "L3", "N0", "N1"]
    order = [0, 1, 5, 2, 6, 7, 3, 4]
    sub = res.iloc[order]
    xx = np.arange(len(sub))
    ax.bar(xx - 0.2, sub.cv_roc_auc, 0.38, yerr=sub.cv_roc_auc_sd, color=C[0], label="5-fold CV (train)",
           error_kw={"elinewidth": 1, "ecolor": "#555"})
    ax.bar(xx + 0.2, sub.val_roc_auc, 0.38, color=C[2], label="hold-out validation")
    ax.axhline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xticks(xx, lab)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Leakage demo: V = valid, L = invalid, N = pure-noise control")
    ax.legend(loc="upper left", ncols=2)
    savefig(fig, "q1_leakage")
    return res


if __name__ == "__main__":
    save_json(env_summary(), "env.json")
    df, y, tr, va, te = make_splits()
    audit(df)
    split_study(df, y, tr, va, te)
    d = load_mi()
    print("dropped by >90% rule:", d["dropped"])
    representations(d)
    leakage_demo(d, df)
