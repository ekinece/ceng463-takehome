"""Question 3 - numerical regression on Infrared Thermography Temperature.

Target: aveOralM (oral temperature, monitor mode, degrees Celsius).
Protocol: quintile-stratified 60/20/20 split (frozen in Q1); hyperparameters by
5-fold CV on TRAIN (metric RMSE); comparison/diagnostics on VALIDATION.
The test split is evaluated once, at the very end, with frozen models.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import C, GREY, SEED, Timer, load_irt, prep_irt, save_json, save_table, savefig

CV = KFold(5, shuffle=True, random_state=SEED)
RMSE = "neg_root_mean_squared_error"


def reg_scores(y, p):
    return {"MAE_C": mean_absolute_error(y, p), "RMSE_C": root_mean_squared_error(y, p), "R2": r2_score(y, p)}


# ==========================================================================
# a) audit
# ==========================================================================
def audit(d):
    raw = pd.read_csv("../data/raw/irt/irt_original.csv")
    df = d["df"]
    y = raw["aveOralM"]
    num = d["num"]
    corr = df.loc[:, num].corr()
    up = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    tcorr = df[num].corrwith(df["aveOralM"]).sort_values(key=abs, ascending=False)
    q1, q3 = y.quantile([.25, .75])
    iqr = q3 - q1
    spl = __import__("common").load_json("splits_irt.json")
    sp = {p: raw.loc[spl[p], "aveOralM"].to_numpy() for p in ("train", "val", "test")}
    summ = pd.DataFrame([
        ("Domain", "Clinical study of infrared thermography vs oral temperature (FDA / U. Maryland), 1,020 adult subjects"),
        ("Target", f"aveOralM, oral temperature in monitor mode (deg C): mean {y.mean():.2f}, sd {y.std():.2f}, "
                   f"range {y.min():.2f}-{y.max():.2f}, skew {y.skew():.2f}"),
        ("Fever tail", f"{(y >= 37.5).sum()} subjects >= 37.5 C ({(y >= 37.5).mean():.1%}), {(y >= 38).sum()} >= 38 C"),
        ("Target outliers (1.5 IQR)", f"{int(((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)).sum())} values outside [{q1 - 1.5 * iqr:.2f}, {q3 + 1.5 * iqr:.2f}]"),
        ("Inputs", f"{len(num)} numeric (4 ambient/setup + {len(num)-4} facial thermal readings) + 3 categorical (Gender, Age bin, Ethnicity)"),
        ("Missing values", f"Distance: {int(raw.Distance.isna().sum())} missing + 1 implausible value (79 m) set to missing by fixed rule"),
        ("Inconsistent categories", "Age bins '21-25', '26-30' overlap with '21-30' (10 subjects); one-hot handles it as its own level"),
        ("Collinearity", f"{int((up.abs() > 0.9).sum())} of {len(up)} numeric pairs with |r| > 0.9; max |r| = {up.abs().max():.4f} (e.g. T_RC1 ~ T_RC_Max1)"),
        ("Strongest predictors", "; ".join(f"{k} r={v:.2f}" for k, v in tcorr.head(4).items())),
        ("Leakage hazard", "aveOralF (fast-mode oral reading of the same subject, r = "
                           f"{raw[['aveOralF', 'aveOralM']].corr().iloc[0, 1]:.2f}) excluded; SubjectID excluded"),
        ("Duplicates", f"{int(raw.drop(columns='SubjectID').duplicated().sum())} duplicate rows; SubjectID unique"),
        ("Partitions", f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])} (quintile-stratified); "
                       f"target mean train {sp['train'].mean():.3f}, val {sp['val'].mean():.3f} (test not inspected)"),
    ], columns=["Aspect", "Finding"])
    save_table(summ, "q3_audit")
    print(summ.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
    axes[0].hist(y, bins=40, color=C[0], edgecolor="white", linewidth=0.4)
    axes[0].axvline(37.5, color=C[7], lw=1.2, ls="--")
    axes[0].text(37.55, axes[0].get_ylim()[1] * 0.85, "37.5 C", color=C[7], fontsize=7)
    axes[0].set(xlabel="aveOralM (deg C)", ylabel="subjects", title="Target distribution (right-skewed fever tail)")
    im = axes[1].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(num)), num, rotation=90, fontsize=5)
    axes[1].set_yticks(range(len(num)), num, fontsize=5)
    axes[1].grid(False)
    axes[1].set_title("Pearson correlation of numeric inputs")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    savefig(fig, "q3_audit")
    top = up.abs().sort_values(ascending=False).head(10)
    save_table(pd.DataFrame({"pair": [f"{a} ~ {b}" for a, b in top.index], "abs_r": top.values}), "q3_top_corr_pairs")


# ==========================================================================
# b) + d) models, tuning, regularisation
# ==========================================================================
def build_models(d):
    num, cat = d["num"], d["cat"]
    P = lambda scale=True: prep_irt(num, cat, scale)
    specs = {
        "Dummy (mean)": (Pipeline([("pre", P()), ("reg", DummyRegressor())]), None),
        "OLS": (Pipeline([("pre", P()), ("reg", LinearRegression())]), None),
        "Ridge": (Pipeline([("pre", P()), ("reg", Ridge())]), {"reg__alpha": list(np.logspace(-3, 3, 25))}),
        "Lasso": (Pipeline([("pre", P()), ("reg", Lasso(max_iter=50000))]), {"reg__alpha": list(np.logspace(-4, 0, 25))}),
        "Decision tree": (Pipeline([("pre", P(False)), ("reg", DecisionTreeRegressor(random_state=SEED))]),
                          {"reg__max_depth": [2, 3, 4, 5, 6, 8, 10, None], "reg__min_samples_leaf": [1, 5, 10, 20, 40]}),
        "Random forest": (Pipeline([("pre", P(False)), ("reg", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1))]),
                          {"reg__max_features": [0.2, 0.33, 0.5, 1.0], "reg__min_samples_leaf": [1, 3, 5, 10]}),
    }
    return specs


def fit_models(d):
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    rows, fitted, searches = [], {}, {}
    for name, (est, grid) in build_models(d).items():
        with Timer() as t:
            if grid:
                gs = GridSearchCV(est, grid, scoring=RMSE, cv=CV, n_jobs=-1, return_train_score=True).fit(Xtr, ytr)
                m, best = gs.best_estimator_, gs.best_params_
                cvr = pd.DataFrame(gs.cv_results_)
                cv_rmse, cv_sd = -cvr.loc[gs.best_index_, "mean_test_score"], cvr.loc[gs.best_index_, "std_test_score"]
                searches[name] = cvr
            else:
                r = cross_validate(est, Xtr, ytr, cv=CV, scoring=RMSE)
                cv_rmse, cv_sd = -r["test_score"].mean(), r["test_score"].std()
                m, best = est.fit(Xtr, ytr), {}
        tr = reg_scores(ytr, m.predict(Xtr))
        va = reg_scores(yva, m.predict(Xva))
        rows.append({"model": name, "best_params": str({k.replace("reg__", ""): (round(v, 5) if isinstance(v, float) else v)
                                                        for k, v in best.items()}),
                     "cv_RMSE_C": cv_rmse, "cv_RMSE_sd": cv_sd, "train_RMSE_C": tr["RMSE_C"],
                     "val_MAE_C": va["MAE_C"], "val_RMSE_C": va["RMSE_C"], "val_R2": va["R2"], "fit_s": t.s})
        fitted[name] = m
        print(rows[-1])
    res = pd.DataFrame(rows)
    save_table(res, "q3_models")
    return fitted, searches, res


def regularisation(d, fitted, searches):
    Xtr, ytr = d["X_train"], d["y_train"]
    pre = prep_irt(d["num"], d["cat"]).fit(Xtr)
    Z = pre.transform(Xtr)
    names = pre.get_feature_names_out()
    yc = ytr - ytr.mean()

    # CV curves over alpha
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    for i, nm in enumerate(["Ridge", "Lasso"]):
        cvr = searches[nm]
        a = cvr["param_reg__alpha"].astype(float)
        axes[0].plot(a, -cvr.mean_test_score, color=C[i], marker="o", ms=3, label=f"{nm} CV")
        axes[0].plot(a, -cvr.mean_train_score, color=C[i], ls=":", label=f"{nm} train")
    axes[0].set(xscale="log", xlabel="alpha", ylabel="RMSE (deg C)", title="5-fold CV error vs regularisation")
    axes[0].legend(fontsize=7)

    # coefficient paths
    alphas_r = np.logspace(-3, 4, 60)
    coefs_r = np.array([Ridge(alpha=a).fit(Z, yc).coef_ for a in alphas_r])
    alphas_l, coefs_l, _ = lasso_path(Z, yc, alphas=np.logspace(-4, 0, 60), max_iter=50000)
    coefs_l = coefs_l.T
    focus = ["T_Max1", "T_OR1", "T_OR_Max1", "canthiMax1", "canthi4Max1", "T_FH_Max1"]
    for ax, A, Cf, ttl, best in [(axes[1], alphas_r, coefs_r, "Ridge coefficient paths", fitted["Ridge"]["reg"].alpha),
                                 (axes[2], alphas_l, coefs_l, "Lasso coefficient paths", fitted["Lasso"]["reg"].alpha)]:
        for j, n in enumerate(names):
            if n in focus:
                ax.plot(A, Cf[:, j], lw=1.6, color=C[focus.index(n)], label=n)
            else:
                ax.plot(A, Cf[:, j], lw=0.6, color="#cfcfcf")
        ax.axvline(best, color=GREY, ls="--", lw=1)
        ax.set(xscale="log", xlabel="alpha", title=ttl)
    axes[1].set_ylabel("standardised coefficient (deg C per sd)")
    axes[2].legend(fontsize=6, loc="upper right")
    fig.subplots_adjust(wspace=0.38)
    savefig(fig, "q3_regularisation")

    # coefficient comparison table: OLS vs Ridge vs Lasso (selected alphas)
    ols = fitted["OLS"]["reg"].coef_
    rid = fitted["Ridge"]["reg"].coef_
    las = fitted["Lasso"]["reg"].coef_
    coef = pd.DataFrame({"feature": names, "OLS": ols, "Ridge": rid, "Lasso": las})
    coef = coef.reindex(coef.OLS.abs().sort_values(ascending=False).index)
    save_table(coef, "q3_coefficients", floatfmt="{:.4f}")
    summ = pd.DataFrame([{
        "model": n, "alpha": a, "L2_norm": np.linalg.norm(c), "L1_norm": np.abs(c).sum(),
        "n_nonzero": int((np.abs(c) > 1e-10).sum()), "max_abs_coef": np.abs(c).max()}
        for n, a, c in [("OLS", 0, ols), ("Ridge", fitted["Ridge"]["reg"].alpha, rid),
                        ("Lasso", fitted["Lasso"]["reg"].alpha, las)]])
    summ["n_features"] = len(names)
    save_table(summ, "q3_shrinkage_summary", floatfmt="{:.4f}")
    print(summ.to_string())

    # bootstrap stability: correlated predictors -> unstable OLS signs, unstable Lasso selection
    rng = np.random.default_rng(SEED)
    B = 200
    sel, s_ols, s_rid = np.zeros(len(names)), [], []
    for b in range(B):
        ii = rng.integers(0, len(yc), len(yc))
        Zb = StandardScaler().fit_transform(SimpleImputer().fit_transform(Xtr[d["num"]].iloc[ii]))
        sel += np.abs(Lasso(alpha=fitted["Lasso"]["reg"].alpha, max_iter=50000).fit(Z[ii], yc[ii]).coef_) > 1e-10
        s_ols.append(LinearRegression().fit(Z[ii], yc[ii]).coef_)
        s_rid.append(Ridge(alpha=fitted["Ridge"]["reg"].alpha).fit(Z[ii], yc[ii]).coef_)
    s_ols, s_rid = np.array(s_ols), np.array(s_rid)
    stab = pd.DataFrame({"feature": names, "lasso_selection_freq": sel / B,
                         "ols_coef_sd": s_ols.std(0), "ridge_coef_sd": s_rid.std(0),
                         "ols_sign_flip_rate": np.minimum((s_ols > 0).mean(0), (s_ols < 0).mean(0)),
                         "ridge_sign_flip_rate": np.minimum((s_rid > 0).mean(0), (s_rid < 0).mean(0))})
    stab = stab[stab.feature.isin(d["num"])].sort_values("ols_coef_sd", ascending=False)
    save_table(stab, "q3_bootstrap_stability")
    print(stab.head(12).round(3).to_string())
    num_Z = Z[:, [list(names).index(n) for n in d["num"]]]
    ev = np.linalg.eigvalsh(np.corrcoef(num_Z.T))
    save_json({"condition_number_numeric_corr": float(ev.max() / ev.min()),
               "smallest_eigenvalue": float(ev.min()),
               "mean_ols_coef_sd_numeric": float(stab.ols_coef_sd.mean()),
               "mean_ridge_coef_sd_numeric": float(stab.ridge_coef_sd.mean())}, "q3_collinearity.json")


# ==========================================================================
# c) complexity curves
# ==========================================================================
def complexity(d):
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    num, cat = d["num"], d["cat"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    rows = []

    def curve(ax, values, make, xlabel, title, log=False):
        tr, cv, va = [], [], []
        for v in values:
            est = make(v)
            r = cross_validate(est, Xtr, ytr, cv=CV, scoring=RMSE, return_train_score=True, n_jobs=-1)
            m = est.fit(Xtr, ytr)
            tr.append(-r["train_score"].mean())
            cv.append(-r["test_score"].mean())
            va.append(root_mean_squared_error(yva, m.predict(Xva)))
            rows.append({"curve": title, "value": str(v), "train_RMSE": tr[-1], "cv_RMSE": cv[-1], "val_RMSE": va[-1]})
        xs = [str(v) for v in values] if not np.issubdtype(type(values[0]), np.number) else values
        ax.plot(xs, tr, marker="o", ms=3, color=C[0], label="train (CV folds)")
        ax.plot(xs, cv, marker="o", ms=3, color=C[1], label="CV validation fold")
        ax.plot(xs, va, marker="s", ms=3, color=C[2], ls="--", label="hold-out validation")
        ax.set(xlabel=xlabel, title=title)
        if log:
            ax.set_yscale("log")

    depths = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
    curve(axes[0], depths, lambda v: Pipeline([("pre", prep_irt(num, cat, False)),
                                                ("reg", DecisionTreeRegressor(max_depth=v, random_state=SEED))]),
          "max_depth", "Decision tree: depth")
    # polynomial degree on the 8 inputs most correlated with the target (inside the pipeline)
    curve(axes[1], [1, 2, 3, 4], lambda v: Pipeline([
        ("pre", prep_irt(num, cat)), ("sel", SelectKBest(f_regression, k=8)),
        ("poly", PolynomialFeatures(v, include_bias=False)), ("sc", StandardScaler()), ("reg", LinearRegression())]),
          "polynomial degree (8 selected inputs)", "OLS: polynomial degree")
    curve(axes[2], [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 44],
          lambda v: Pipeline([("pre", prep_irt(num, cat)), ("sel", SelectKBest(f_regression, k=v)),
                              ("reg", LinearRegression())]),
          "k best features (selected in-fold)", "OLS: number of features")
    # learning curve (training-set size) for OLS vs RF
    for i, (nm, est) in enumerate([("OLS", Pipeline([("pre", prep_irt(num, cat)), ("reg", LinearRegression())])),
                                   ("Random forest", Pipeline([("pre", prep_irt(num, cat, False)),
                                                               ("reg", RandomForestRegressor(200, random_state=SEED, n_jobs=-1))]))]):
        sz, trs, tes = learning_curve(est, Xtr, ytr, cv=CV, scoring=RMSE, train_sizes=np.linspace(0.1, 1, 8), n_jobs=-1)
        axes[3].plot(sz, -trs.mean(1), color=C[i * 2], ls=":", label=f"{nm} train")
        axes[3].plot(sz, -tes.mean(1), color=C[i * 2], marker="o", ms=3, label=f"{nm} CV")
        for s_, a_, b_ in zip(sz, -trs.mean(1), -tes.mean(1)):
            rows.append({"curve": f"learning curve {nm}", "value": str(s_), "train_RMSE": a_, "cv_RMSE": b_, "val_RMSE": np.nan})
    axes[3].set(xlabel="training examples", title="Learning curves")
    axes[0].set_ylabel("RMSE (deg C)")
    axes[0].legend(fontsize=7)
    axes[3].legend(fontsize=6)
    savefig(fig, "q3_complexity")
    save_table(pd.DataFrame(rows), "q3_complexity")


# ==========================================================================
# e) metrics, diagnostic plots, residual investigation
# ==========================================================================
def diagnostics(d, fitted, res):
    Xva, yva = d["X_val"], d["y_val"]
    raw = pd.read_csv("../data/raw/irt/irt_original.csv").set_index("SubjectID")
    best = res[res.model != "Dummy (mean)"].sort_values("cv_RMSE_C").iloc[0].model
    lin = "Ridge"
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.6))
    fig.subplots_adjust(hspace=0.5, wspace=0.32)
    for col, nm in enumerate([lin, best] if best != lin else [lin, "Random forest"]):
        p = fitted[nm].predict(Xva)
        r = yva - p
        ax = axes[0, col]
        ax.scatter(yva, p, s=10, color=C[0], alpha=0.7, edgecolor="white", linewidth=0.3)
        lo, hi = min(yva.min(), p.min()) - 0.1, max(yva.max(), p.max()) + 0.1
        ax.plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=1)
        ax.set(xlabel="actual (deg C)", ylabel="predicted (deg C)", title=f"{nm}: predicted vs actual (val)")
        ax = axes[1, col]
        ax.scatter(p, r, s=10, color=C[1], alpha=0.7, edgecolor="white", linewidth=0.3)
        ax.axhline(0, color=GREY, ls="--", lw=1)
        top = np.argsort(-np.abs(r))[:6]
        for i in top:
            ax.annotate(str(d["id_val"][i]), (p[i], r[i]), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set(xlabel="predicted (deg C)", ylabel="residual = actual - predicted", title=f"{nm}: residuals vs predicted")
    savefig(fig, "q3_diagnostics")

    # largest validation residuals of the selected linear model and the best model
    rows = []
    for nm in dict.fromkeys([lin, best]):
        p = fitted[nm].predict(Xva)
        r = yva - p
        for i in np.argsort(-np.abs(r))[:6]:
            sid = d["id_val"][i]
            x = Xva.iloc[i]
            rows.append({"model": nm, "SubjectID": sid, "actual": yva[i], "pred": p[i], "residual": r[i],
                         "aveOralF_same_subject": raw.loc[sid, "aveOralF"],
                         "oral_mode_gap": raw.loc[sid, "aveOralM"] - raw.loc[sid, "aveOralF"],
                         "T_OR1": x.T_OR1, "canthiMax1": x.canthiMax1, "T_atm": x.T_atm, "Humidity": x.Humidity,
                         "Distance": x.Distance, "Age": x.Age, "Gender": x.Gender})
    R = pd.DataFrame(rows)
    save_table(R, "q3_top_residuals", floatfmt="{:.2f}")
    print(R.round(2).to_string())

    # residual pattern summaries: by target range, fast/monitor-mode disagreement
    p = fitted[lin].predict(Xva)
    r = yva - p
    gap = (raw.loc[d["id_val"], "aveOralM"] - raw.loc[d["id_val"], "aveOralF"]).to_numpy()
    band = pd.cut(yva, [0, 36.8, 37.2, 37.5, 45], labels=["<36.8", "36.8-37.2", "37.2-37.5", ">=37.5"])
    g = pd.DataFrame({"band": band, "res": r}).groupby("band", observed=True).agg(
        n=("res", "size"), mean_residual=("res", "mean"), MAE=("res", lambda s: s.abs().mean())).reset_index()
    save_table(g, "q3_residual_by_band")
    save_json({"corr_abs_residual_vs_abs_mode_gap": float(np.corrcoef(np.abs(r), np.abs(gap))[0, 1]),
               "corr_residual_vs_actual": float(np.corrcoef(r, yva)[0, 1]),
               "best_model_by_cv": best}, "q3_residual_stats.json")
    print(g.to_string())


if __name__ == "__main__":
    d = load_irt()
    audit(d)
    fitted, searches, res = fit_models(d)
    regularisation(d, fitted, searches)
    complexity(d)
    diagnostics(d, fitted, res)
    import joblib
    from common import MOD
    joblib.dump(fitted, MOD / "q3_models.joblib")
