"""Test fold (fold -1, 189 patients): evaluation of the final configurations, run ONCE at the end.

The configurations were chosen by 5-fold CV only (notebook 07): CNN and RNN, audio only, augmentation on,
ensemble of 4 seeds (42, 1, 2, 3) = 20 fold models each. The decision thresholds are tuned on the averaged
out-of-fold predictions of the same 20 models (CV patients only), before looking at the test fold.

For transparency the script first recomputes the earlier single-seed test (seed 42, run on 2026-11-13,
thresholds of results/{cnn,rnn}/cv_summary.json); those numbers were already known (0.751 / 0.789).

The rnn_final_s* runs (bonus) cannot be evaluated here: they were trained with the test patients.

Usage: python -m src.test_fold        -> results/test_fold_4seeds.json
"""
import json

import numpy as np
import pandas as pd

from src.datasets import load_processed
from src.evaluate import RESULTS_DIR, load_oof, patient_scores, predict_rule, result_dir, tune_thresholds
from src.metrics import report
from src.models.cnn import DEFAULT_CNN_CFG, load_runs as load_cnn_runs, predict_ensemble_cnn
from src.models.rnn import load_runs as load_rnn_runs, predict_ensemble_rnn

SEEDS = {"CNN": ["cnn", "cnn_s1", "cnn_s2", "cnn_s3"], "RNN": ["rnn", "rnn_s1", "rnn_s2", "rnn_s3"]}


def test_probs(model, name, d, te):
    if model == "CNN":
        return predict_ensemble_cnn(load_cnn_runs(result_dir(name)), d, te, DEFAULT_CNN_CFG | {"num_workers": 0})
    runs, cfg = load_rnn_runs(result_dir(name))
    assert not cfg.get("include_test", False), f"{name} was trained with the test fold"
    return predict_ensemble_rnn(runs, d, te, cfg | {"num_workers": 0})


def summarise(pat, t):
    r = report(pat["murmur"], predict_rule(pat, *t))
    return {"thresholds": list(t), "wa": round(float(r["weighted_accuracy"]), 4),
            "recall": {c: round(float(v), 3) for c, v in r["recall"].items()},
            "confusion_pred_rows_true_cols": r["confusion"].tolist(), "n_patients": int(len(pat))}


def main():
    d = load_processed()
    te = (d.windows.fold == -1).to_numpy()
    out = {"note": "fold -1 = 189 test patients; confusion rows = predicted, columns = true (P, U, A)"}
    for model, names in SEEDS.items():
        per_run = {n: test_probs(model, n, d, te) for n in names}
        # 1) earlier single-seed result (already known), recomputed as a check
        t42 = tuple(json.loads((result_dir(names[0]) / "cv_summary.json").read_text())["thresholds"])
        seed42 = summarise(patient_scores(d.windows[te], per_run[names[0]]), t42)
        # 2) final configuration: 4-seed ensemble, thresholds from the CV out-of-fold predictions
        oof = [load_oof(n) for n in names]
        pat_cv = patient_scores(d.windows.loc[oof[0][0]], np.mean([p for _, p in oof], axis=0))
        t_ens, _ = tune_thresholds(pat_cv)
        ens = summarise(patient_scores(d.windows[te], np.mean(list(per_run.values()), axis=0)), t_ens)
        out[model] = {"seed42_checked": seed42, "ensemble_4_seeds": ens}
        print(f"{model}: seed 42 (check) WA {seed42['wa']:.3f} | 4-seed ensemble WA {ens['wa']:.3f} "
              f"thresholds {t_ens} recall {ens['recall']}")
        print(pd.DataFrame(ens["confusion_pred_rows_true_cols"], index=["pred P", "pred U", "pred A"],
                           columns=["true P", "true U", "true A"]))
    (RESULTS_DIR / "test_fold_4seeds.json").write_text(json.dumps(out, indent=2))
    print("->", RESULTS_DIR / "test_fold_4seeds.json")


if __name__ == "__main__":
    main()
