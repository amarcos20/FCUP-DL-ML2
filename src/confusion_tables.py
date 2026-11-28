"""Patient-level confusion matrices of the two final classifiers (CNN and RNN, 4-seed ensembles).

CV (753 patients): the oof.csv of the 4 seeds are averaged, then patient_scores + cv_report (thresholds of each
fold tuned on the other 4 folds, nested), exactly as src.compare_runs and notebook 07.
Test fold (189 patients): read from results/test_fold_4seeds.json (written once by src.test_fold); nothing is
recomputed on the test fold here.

Rows = predicted, columns = true (Present, Unknown, Absent), as in the project statement.

Usage: python -m src.confusion_tables      -> results/confusion_cv_4seeds.json
"""
import json

import numpy as np
import pandas as pd

from src.data import CLASSES
from src.datasets import PROC_DIR
from src.evaluate import RESULTS_DIR, cv_report, load_oof, patient_scores

SEEDS = {"CNN": ["cnn", "cnn_s1", "cnn_s2", "cnn_s3"], "RNN": ["rnn", "rnn_s1", "rnn_s2", "rnn_s3"]}


def cv_confusion(windows, names):
    oof = [load_oof(n) for n in names]
    idx = oof[0][0]
    if not all(np.array_equal(idx, i) for i, _ in oof):
        raise SystemExit(f"out-of-fold windows differ between {names}")
    table, _, rep = cv_report(patient_scores(windows.loc[idx], np.mean([p for _, p in oof], axis=0)))
    return {"runs": names, "wa_mean_folds": round(float(table["WA (tuned)"].mean()), 4),
            "wa_std_folds": round(float(table["WA (tuned)"].std()), 4),
            "wa_pooled": round(float(rep["weighted_accuracy"]), 4),
            "recall": {c: round(float(v), 3) for c, v in rep["recall"].items()},
            "confusion_pred_rows_true_cols": rep["confusion"].tolist(), "n_patients": int(rep["confusion"].sum())}


def show(title, m, wa):
    print(f"\n{title}  (WA {wa:.3f})")
    print(pd.DataFrame(m, index=[f"pred {c}" for c in CLASSES], columns=[f"true {c}" for c in CLASSES]))


def main():
    windows = pd.read_csv(PROC_DIR / "windows.csv")
    test = json.loads((RESULTS_DIR / "test_fold_4seeds.json").read_text())
    out = {"note": "rows = predicted, columns = true (Present, Unknown, Absent); 4-seed ensembles (42, 1, 2, 3). "
                   "cv: 753 patients, nested thresholds; test: fold -1, 189 patients, copied from "
                   "results/test_fold_4seeds.json (ensemble_4_seeds)"}
    for model, names in SEEDS.items():
        cv = cv_confusion(windows, names)
        te = test[model]["ensemble_4_seeds"]
        out[model] = {"cv": cv, "test": te}
        show(f"{model}, CV ({cv['n_patients']} patients)", cv["confusion_pred_rows_true_cols"], cv["wa_mean_folds"])
        show(f"{model}, test fold ({te['n_patients']} patients)", te["confusion_pred_rows_true_cols"], te["wa"])
    path = RESULTS_DIR / "confusion_cv_4seeds.json"
    path.write_text(json.dumps(out, indent=2))
    print("\n->", path)


if __name__ == "__main__":
    main()
