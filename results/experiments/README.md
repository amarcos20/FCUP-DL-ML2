# Experiments (not the final models)

The two final classifiers are in `results/cnn/` and `results/rnn/`. Everything here was trained with the
same folds and evaluated with the same protocol (`src.evaluate`), and is only used for comparison in
`notebooks/06_cnn_rnn.ipynb` (and in the slides).

| Folder | What | WA (5-fold CV, CNN / RNN) | Outcome |
|---|---|---|---|
| `mlp` | First approach: MLP on 99 summary features per 4 s window | 0.648 | replaced by the RNN |
| `cnn_plateau`, `rnn_plateau` | + ReduceLROnPlateau | 0.756 / 0.766 | rejected |
| `cnn_wa`, `rnn_wa` | + early stopping on validation WA instead of loss | 0.752 / 0.753 | rejected |
| `cnn_plateau_wa`, `rnn_plateau_wa` | both changes | 0.773 / 0.750 | rejected |
| `rnn_att` | RNN with attention pooling instead of mean | 0.762 | rejected |
| `hearheart_arch` | Challenge 2022 winner's network with our input and training | 0.715 | literature comparison |
| `hearheart` | Challenge 2022 winner's full recipe, re-implemented | 0.750 | literature comparison |

Final models for reference (seed 42, `cnn` and `rnn`): CNN 0.767, RNN 0.761. **Adoption rule, fixed before seeing the
results** (applied by `src/compare_runs.py`): a change is kept only if it raises the mean WA by more than 0.02
(about one fold standard deviation) and wins in at least 4 of the 5 folds; otherwise the simpler version stays.
No iteration passed it (the best, `cnn_plateau_wa`, gains +0.006).

## Sensitivity of the RNN to the learning rate and dropout

The final models use lr 1e-3 and dropout 0.3 (between the GRU layers and before the output layer), fixed at the
start and never varied. The training curves of `rnn*` motivated a check: the best epoch (minimum validation
loss) is early (mean 8.8, range 4-19) and the validation loss then rises while the training loss keeps
falling. This is a sensitivity analysis, not a search: two values, 4 seeds each (42, 1, 2, 3), 5 CV folds only,
everything else at the defaults, compared with `rnn, rnn_s1..s3` (`scripts/submit_sensitivity.sh`,
`results/comparison_sensitivity_rnn.json`; the runs are in `results/`).

| Configuration | WA, mean ± sd over seeds | WA, 4-seed ensemble | Recall P / U / A (ens.) | AUC Present (ens.) | Folds better | Best epoch (mean) | Decision |
|---|---|---|---|---|---|---|---|
| reference (lr 1e-3, dropout 0.3) | 0.767 ± 0.006 | 0.767 | 0.83 / 0.19 / 0.85 | 0.928 | - | 8.8 | final |
| `--lr 3e-4` (`rnn_lr3e-4_s*`) | 0.762 ± 0.019 | 0.767 | 0.82 / 0.17 / 0.88 | 0.914 | 1/5 | 13.6 | not adopted (-0.005) |
| `--dropout 0.5 --rnn-dropout 0.5` (`rnn_do05_s*`) | 0.761 ± 0.016 | 0.757 | 0.81 / 0.13 / 0.87 | 0.924 | 2/5 | 9.6 | not adopted (-0.005) |

Neither change passes the adoption rule; both differences are within the seed noise (sd 0.006-0.019). The lower
lr does what was expected of it, i.e. it delays the best epoch (8.8 -> 13.6) and the validation loss rises less
after it (+0.044 vs +0.096 from the best epoch to the stop), but reaches the same minimum (0.694 vs 0.676) and the
same WA. Dropout 0.5 changes neither the best epoch nor the train / validation gap (+0.278 vs +0.281 at the stop).
The early best epoch is therefore not a symptom of a badly chosen lr or of too little dropout: with ~750
patients the RNN reaches its best validation loss within a few epochs and early stopping already keeps that
epoch. The final models are unchanged.

`src.evaluate.result_dir(name)` resolves a run name to `results/<name>` or `results/experiments/<name>`,
so code and notebooks refer to runs by name only. New runs are written to `results/<name>`.

What is committed per folder: `oof.csv`, `cv_summary.json` and `history_fold*.csv` (and `rec_oof.csv` for
`hearheart`). The fold models (`fold*.pt`) are not in the repository; rerun the command of an experiment to get them.
