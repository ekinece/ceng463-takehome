"""Explain why the Decision Tree's validation Macro-F1 differs between Q4 (0.690) and Q5 (0.698).

Q4 scores every model with sklearn's predict(), i.e. argmax of the class probabilities.
When a leaf holds exactly 50 % deaths (p = 0.5), argmax picks the first class ("survived").
Q5 (robustness, MCDA, frozen test rule) uses the explicit rule  p >= 0.5  ->  "died".
The two rules only disagree on patients whose leaf probability is exactly 0.5.
This script counts them. It uses the saved model and the validation split only (no refit, no test data).
"""
import joblib
import numpy as np
from sklearn.metrics import f1_score

from common import MOD, load_mi, save_json

if __name__ == "__main__":
    d = load_mi()
    Xva, yva = d["X_val"], np.asarray(d["y_val"])
    m = joblib.load(MOD / "q4_Decision_Tree.joblib")
    p = m.predict_proba(Xva)[:, 1]
    argmax_pred = m.predict(Xva)
    thr_pred = (p >= 0.5).astype(int)
    tie = p == 0.5
    out = {
        "n_val": int(len(yva)),
        "n_tied_at_0.5": int(tie.sum()),
        "tied_true_died": int(yva[tie].sum()),
        "tied_true_survived": int((1 - yva[tie]).sum()),
        "n_predictions_that_differ": int((argmax_pred != thr_pred).sum()),
        "val_macro_f1_predict_argmax_Q4": float(f1_score(yva, argmax_pred, average="macro")),
        "val_macro_f1_threshold_0.5_Q5": float(f1_score(yva, thr_pred, average="macro")),
    }
    save_json(out, "dt_tie_check.json")
    print(out)
