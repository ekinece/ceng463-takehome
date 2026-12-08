"""Shared utilities for the CENG 463 take-home study.

Everything that must be identical across questions lives here: paths, the
random seed, dataset loading, feature-group definitions, preprocessing
builders, metric helpers, LaTeX table export and the plotting style.
"""
from __future__ import annotations

import json
import os
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore")
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, OneHotEncoder,
                                   StandardScaler)

# --------------------------------------------------------------------------
# Paths and global constants
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"
MOD = RES / "models"
for _p in (TAB, FIG, MOD):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 463          # course code; used for every random operation
N_JOBS = int(os.environ.get("N_JOBS", "-1"))

# Categorical palette (validated reference instance, light mode), fixed order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
     "#6a4ce2", "#ec4647"]
GREY = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
    "lines.linewidth": 2.0, "lines.markersize": 5,
    "legend.frameon": False, "legend.fontsize": 8,
    "axes.prop_cycle": matplotlib.cycler(color=C),
})


def savefig(fig, name: str):
    """Save a figure as PDF (for LaTeX) and PNG (for quick viewing)."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Table export (CSV + LaTeX, no jinja2 dependency)
# --------------------------------------------------------------------------
def _tex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


def save_table(df: pd.DataFrame, name: str, floatfmt: str = "{:.3f}",
               index: bool = False, caption: str | None = None):
    """Write `df` to results/tables/<name>.csv and a booktabs .tex fragment."""
    df.to_csv(TAB / f"{name}.csv", index=index)
    d = df.reset_index() if index else df
    cols = list(d.columns)
    align = "".join("r" if pd.api.types.is_numeric_dtype(d[c]) else "l" for c in cols)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(_tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("--" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(_tex_escape(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    return df


def save_json(obj, name: str):
    (RES / name).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0


# --------------------------------------------------------------------------
# Classification dataset: Myocardial Infarction Complications (UCI #579)
# --------------------------------------------------------------------------
MI_OUTCOMES = ["FIBR_PREDS", "PREDS_TAH", "JELUD_TAH", "FIBR_JELUD", "A_V_BLOK",
               "OTEK_LANC", "RAZRIV", "DRESSLER", "ZSN", "REC_IM", "P_IM_STEN",
               "LET_IS"]
# Columns 93-105 of the original numbering: only known 1-3 days after admission.
MI_POST_ADMISSION = ["R_AB_1_n", "R_AB_2_n", "R_AB_3_n", "NA_R_1_n", "NA_R_2_n",
                     "NA_R_3_n", "NOT_NA_1_n", "NOT_NA_2_n", "NOT_NA_3_n"]
MI_CONT = ["AGE", "S_AD_KBRIG", "D_AD_KBRIG", "S_AD_ORIT", "D_AD_ORIT",
           "K_BLOOD", "NA_BLOOD", "ALT_BLOOD", "AST_BLOOD", "KFK_BLOOD",
           "L_BLOOD", "ROE"]
MI_ORD = ["INF_ANAM", "STENOK_AN", "FK_STENOK", "IBS_POST", "GB", "DLIT_AG",
          "ZSN_A", "ant_im", "lat_im", "inf_im", "post_im", "TIME_B_S"]
MI_DROP_MISSING = 0.90   # a-priori rule: drop predictors >90% missing on TRAIN
TARGET = "LETHAL"
CLASS_NAMES = ["survived", "died"]


def load_mi_raw() -> pd.DataFrame:
    return pd.read_csv(DATA / "mi" / "mi_original.csv")


def mi_feature_lists(df: pd.DataFrame, admission_only: bool = True):
    """Return (all_inputs, cont, ord, bin) for the MI data."""
    inputs = [c for c in df.columns if c not in MI_OUTCOMES + ["ID", TARGET]]
    if admission_only:
        inputs = [c for c in inputs if c not in MI_POST_ADMISSION]
    cont = [c for c in inputs if c in MI_CONT]
    ordc = [c for c in inputs if c in MI_ORD]
    binc = [c for c in inputs if c not in cont + ordc]
    return inputs, cont, ordc, binc


def load_mi(include_test: bool = False):
    """Load MI data + the frozen split. Returns dict with X/y for each part.

    The test partition is only materialised when `include_test=True`, which
    only the final-evaluation step of q5_selection.py does.

    Predictors with >90% missingness on the *training* split are removed
    (rule fixed in advance; computed on train only).
    """
    df = load_mi_raw()
    df[TARGET] = (df["LET_IS"] > 0).astype(int)
    sp = load_json("splits_mi.json")
    inputs, cont, ordc, binc = mi_feature_lists(df)
    tr = df.loc[sp["train"]]
    miss = tr[inputs].isna().mean()
    dropped = miss[miss > MI_DROP_MISSING].index.tolist()
    keep = lambda L: [c for c in L if c not in dropped]
    inputs, cont, ordc, binc = keep(inputs), keep(cont), keep(ordc), keep(binc)
    out = {"df": df, "inputs": inputs, "cont": cont, "ord": ordc, "bin": binc,
           "dropped": dropped}
    for part in ("train", "val") + (("test",) if include_test else ()):
        idx = sp[part]
        out[f"X_{part}"] = df.loc[idx, inputs].reset_index(drop=True)
        out[f"y_{part}"] = df.loc[idx, TARGET].to_numpy()
        out[f"id_{part}"] = df.loc[idx, "ID"].to_numpy()
    return out


# ---- preprocessing builders (all fitted inside pipelines => fold-safe) ----
def prep_dense(cont, ordc, binc, scale: bool = True, missing_info: bool = True):
    """Representation for LR / k-NN / Gaussian NB.

    continuous : median impute + missing indicator (+ standardise)
    ordinal    : constant(-1) impute -> one-hot, unknown categories ignored
    binary     : most-frequent impute + missing indicator

    If `missing_info` is False, no indicators and no "missing" category are
    created (sensitivity analysis: is missingness itself carrying the signal?).
    """
    num = [("imp", SimpleImputer(strategy="median", add_indicator=missing_info))]
    if scale:
        num.append(("sc", StandardScaler()))
    ord_imp = (SimpleImputer(strategy="constant", fill_value=-1) if missing_info
               else SimpleImputer(strategy="most_frequent"))
    return ColumnTransformer([
        ("cont", Pipeline(num), cont),
        ("ord", Pipeline([("imp", ord_imp),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), ordc),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=missing_info), binc),
    ], verbose_feature_names_out=False)


def prep_discrete(cont, ordc, binc, n_bins: int = 5):
    """Fully categorical one-hot representation for Bernoulli NB.

    continuous values are quantile-binned (bin edges learned on the training
    fold only); every column becomes indicator features; unknown -> all zeros.
    """
    return ColumnTransformer([
        ("cont", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                           ("kb", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense",
                                                   strategy="quantile",
                                                   quantile_method="averaged_inverted_cdf"))]),
         cont),
        ("ord", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), ordc),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=True), binc),
    ], verbose_feature_names_out=False)


def prep_tree(cont, ordc, binc):
    """Representation for tree models: no scaling, ordinal codes kept as numbers.

    Trees are invariant to monotone transforms, so scaling is irrelevant;
    ordinal codes are meaningful thresholds; missingness is exposed through
    indicators so a split can use it.
    """
    return ColumnTransformer([
        ("cont", SimpleImputer(strategy="median", add_indicator=True), cont),
        ("ord", SimpleImputer(strategy="constant", fill_value=-1), ordc),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=True), binc),
    ], verbose_feature_names_out=False)


class RandomOverSampler(ClassifierMixin, BaseEstimator):
    """Meta-estimator: duplicate minority rows at random *inside fit only*.

    Because resampling happens in `fit`, it is applied only to training folds
    in CV and never to validation/test rows (leakage-safe by construction).
    """

    def __init__(self, estimator=None, random_state=SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y)
        cls, cnt = np.unique(y, return_counts=True)
        idx = [np.arange(len(y))]
        for c, n in zip(cls, cnt):
            if n < cnt.max():
                idx.append(rng.choice(np.flatnonzero(y == c), cnt.max() - n, replace=True))
        idx = np.concatenate(idx)
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


# --------------------------------------------------------------------------
# Regression dataset: Infrared Thermography Temperature (UCI #925)
# --------------------------------------------------------------------------
IRT_TARGET = "aveOralM"
IRT_CAT = ["Gender", "Age", "Ethnicity"]
IRT_EXCLUDE = ["SubjectID", "aveOralF", "aveOralM"]


def clean_irt(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, label-free cleaning rules fixed before modelling.

    * Distance > 5 m is physically implausible for the protocol (~0.5-1 m) ->
      set to NaN (to be imputed inside the pipeline).
    * Age bin '21-30' overlaps '21-25'/'26-30' (inconsistent coding) -> kept as
      its own category; OneHotEncoder handles it. Nothing is learned here.
    """
    df = df.copy()
    df.loc[df["Distance"] > 5, "Distance"] = np.nan
    return df


def load_irt(include_test: bool = False):
    df = clean_irt(pd.read_csv(DATA / "irt" / "irt_original.csv"))
    sp = load_json("splits_irt.json")
    feats = [c for c in df.columns if c not in IRT_EXCLUDE]
    num = [c for c in feats if c not in IRT_CAT]
    out = {"df": df, "features": feats, "num": num, "cat": IRT_CAT}
    for part in ("train", "val") + (("test",) if include_test else ()):
        idx = sp[part]
        out[f"X_{part}"] = df.loc[idx, feats].reset_index(drop=True)
        out[f"y_{part}"] = df.loc[idx, IRT_TARGET].to_numpy()
        out[f"id_{part}"] = df.loc[idx, "SubjectID"].to_numpy()
    return out


def prep_irt(num, cat, scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", drop=None,
                                               sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def scores(y, pred, proba=None) -> dict:
    d = {"accuracy": accuracy_score(y, pred),
         "macro_f1": f1_score(y, pred, average="macro"),
         "f1_died": f1_score(y, pred, pos_label=1, zero_division=0)}
    if proba is not None:
        d["roc_auc"] = roc_auc_score(y, proba)
        d["pr_auc"] = average_precision_score(y, proba)
    return d


def env_summary() -> dict:
    import platform
    import sklearn
    import scipy
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.1f} GB"
    except Exception:
        ram = "n/a"
    return {"python": platform.python_version(), "os": platform.platform(),
            "cpu": platform.processor(), "logical_cores": os.cpu_count(),
            "ram": ram, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__}
