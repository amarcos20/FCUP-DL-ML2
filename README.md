# ML II 2026/27 — Heart murmur detection (CirCor DigiScope)

Machine Learning II (CC3043), DCC/FCUP · group **PL3 G08**: Afonso Marcos (202404088), Pedro Afonso (202404125),
Rafael Costa (202300278).

Patient-level classification of `Murmur` (Present / Unknown / Absent) from phonocardiograms, evaluated with the
PhysioNet Challenge 2022 weighted accuracy (WA: each Present counts 5, Unknown 3, Absent 1). Always predicting
Present gives WA 0.50, the baseline to beat.

## Results

The two classifiers of the project get the same input (log-mel spectrogram of 4 s windows) and the same training
and evaluation.

| Model | Code | WA, 5-fold CV (753 patients), 4-seed ensemble | WA, test fold (189 patients), 4-seed ensemble |
|---|---|---|---|
| **CNN 2D** (4 strided conv blocks, 106 k parameters) | `src/models/cnn.py` | **0.763 ± 0.032** | 0.756 |
| **RNN** (2-layer bidirectional GRU, 116 k parameters) | `src/models/rnn.py` | **0.767 ± 0.043** | **0.814** |

Each model is the ensemble of 4 seeds (42, 1, 2, 3; runs `cnn, cnn_s1..s3` and `rnn, rnn_s1..s3`); ± is the standard
deviation over the 5 CV folds. For reference, the first single-seed runs (seed 42, `results/cnn`, `results/rnn`) gave
CV 0.767 ± 0.021 / 0.761 ± 0.037 and test fold 0.751 / 0.789. Between seeds the CV WA varies 0.015 (CNN) and 0.006
(RNN): the adoption rule cannot separate the two models, and the RNN was chosen for its stability across seeds.

Patient-level confusion matrices (CV and test fold, rows = predicted, columns = true):
`python -m src.confusion_tables` -> `results/confusion_cv_4seeds.json`. Per-class recall and final thresholds of
each run are in `results/<run>/cv_summary.json`.

For comparison (same folds and evaluation, in `results/experiments/`): the MLP we started with, 0.648 ± 0.026;
HearHeart, winner of the Challenge, re-implemented from its official code, 0.750 ± 0.030.

**Final experiments and submission** (`notebooks/07_final_experiments.ipynb`, 4 seeds per configuration):

| 4-seed ensemble, 5-fold CV | CNN | RNN |
|---|---|---|
| audio, with data augmentation (reference) | 0.763 | **0.767** |
| without data augmentation | 0.712 | 0.731 |
| + age + height from the start (wide branch) | 0.757 | 0.767 |
| + age + height by stacking (logistic regression) | 0.740 | 0.769 |

Augmentation is clearly useful; no demographic variant passes the adoption rule (+0.02 WA and better in ≥ 4/5
folds). The hidden-set submission is therefore the **RNN, audio only, 4 seeds retrained with the test fold**
(`rnn_final_s{42,1,2,3}`, CV WA of the ensemble 0.771).

## What is in this repository

| Included | Not included (gitignored) |
|---|---|
| code (`src/`), notebooks with their outputs, SLURM scripts | the CirCor dataset (`data/`): download it with `download_data.py` |
| `splits/split.csv` (the patient-level split used everywhere) | pre-processed arrays (`data/processed/`, rebuilt by `src.prepare_data`) |
| per run: `oof.csv`, `cv_summary.json`, `history_fold*.csv` | **trained models (`fold*.pt`)**: retrain them to predict (see below) |
| EDA figures, the slides (`Deteção de sopros cardíacos — PL3 G08.pdf`) | the hidden test set of the bonus (`data/hidden/`) |
| `submission/PL3_G08_test_results.csv` (bonus predictions) | training logs, local notes, papers we did not implement |

The cross-validation numbers (WA, confusion matrices, thresholds, comparisons) are recomputed from the committed
`oof.csv` files, so they can be checked without the models. Only the test-fold evaluation (`src.test_fold`) and the
attention analysis of `notebooks/06_cnn_rnn.ipynb` load the fold models; their outputs are saved in
`results/test_fold_4seeds.json` and in the notebook.

## Setup

```bash
conda create -n ml2 python=3.12 -y && conda activate ml2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # or the CUDA wheels
python download_data.py       # ~590 MB -> data/circor/ (PhysioNet's open S3 mirror)
python -m src.prepare_data    # -> data/processed/ (log-mels + MLP features, ~1-3 min with all cores)
```

`data/circor/` or the official zip extracted into `data/` both work (`src/data.py` finds either).
`python -m src.make_split` regenerates `splits/split.csv`, which is already committed.

## Training (5 CV folds; the test fold is never used)

```bash
python -m src.models.cnn      # ~10 min on one GPU -> results/cnn/  (defaults = the final model)
python -m src.models.rnn      # ~10 min on one GPU -> results/rnn/
python -m src.models.mlp      # ~20 s on CPU      -> results/experiments/mlp/
```

Each run writes `oof.csv` (out-of-fold window probabilities, indexed by the row of `data/processed/windows.csv`),
`cv_summary.json` (config, nested-CV WA, confusion matrix, final thresholds), `history_fold*.csv` and the five
fold models `fold*.pt`. The rejected iterations are reproduced with flags and a new name, e.g.
`python -m src.models.cnn --scheduler plateau --name cnn_plateau` (`--monitor wa`, and `--pool attention` for the
RNN); see `results/experiments/README.md`. On Deucalion: `scripts/deucalion_cnn.sbatch` /
`scripts/deucalion_rnn.sbatch` (arguments are passed to the module), results fetched with
`bash scripts/fetch_deucalion.sh <name>`.

## Predictions for new patients (bonus)

Needs the `fold*.pt` of the model, i.e. train it first (above).

```bash
python -m src.predict --wav-dir path/to/wavs --models cnn --out predictions.csv   # columns patient_id,murmur
python -m src.predict --wav-dir path/to/wavs --models rnn rnn_s1 rnn_s2 rnn_s3     # ensemble of runs
```

Files must be named `<patient_id>_<location>.wav` (CirCor convention). The recordings go through the same
pre-processing as in training; the 5 fold models are averaged; windows are averaged per recording and each patient
takes the maximum over its recordings; the final thresholds of `results/<model>/cv_summary.json` give the label.

Hidden test set of the bonus (100 patients, campaign CC2015, no labels) in `data/hidden/CirCor_test_students/`.
The submission follows its template `PLX_GYY_test_results.csv` (columns `ID,Murmur`, all 100 rows); `--template`
keeps the template's row order and stops if a patient is missing, `--probs` also saves the patient scores.
The submitted file is produced by `scripts/submit_final.sh rnn` (next section), which runs:

```bash
D=data/hidden/CirCor_test_students
python -m src.predict --wav-dir $D/test_data --models rnn_final_s42 rnn_final_s1 rnn_final_s2 rnn_final_s3 \
    --demographics $D/test_data_participants.csv --template $D/PLX_GYY_test_results.csv \
    --out submission/PL3_G08_test_results.csv --probs
```

## Final experiments and final model

| Question | How | Runs |
|---|---|---|
| Does data augmentation help? | `--no-spec-augment --no-random-crop` | `{cnn,rnn}_noaug_s{42,1,2,3}` |
| Demographics from the start? | wide branch, `--demo age height` (`src/demographics.py`) | `{cnn,rnn}_demo_s{42,1,2,3}` |
| Demographics on top of the audio model? | stacking, `src/stacking.py` (no retraining) | `stack_{cnn,rnn}/` |
| Sensitivity of the RNN to lr and dropout (not a tuning; nothing adopted) | `--lr 3e-4`; `--dropout 0.5 --rnn-dropout 0.5` (`scripts/submit_sensitivity.sh`) | `rnn_lr3e-4_s*`, `rnn_do05_s*`: WA 0.762 / 0.761 vs 0.767 |
| Final model of the hidden set | RNN retrained with the test fold, `--include-test` | `rnn_final_s{42,1,2,3}` |

The demographic fields (age group + height) were chosen in `notebooks/01_eda.ipynb` §10. Every number is
recomputed from `oof.csv` (`src/compare_runs.py`, notebook 07). On Deucalion (`ACC` = GPU account of `sbatch -A`):

```bash
export PROJ=/projects/F202500007HPCVLABUPORTO/amarcos.up ACC=<account_g>
bash scripts/submit_experiments.sh        # 16 trainings + stacking + comparisons (or one block: noaug | demo | stack)
bash scripts/submit_final.sh rnn          # final model + hidden-set prediction
bash scripts/submit_sensitivity.sh   # RNN sensitivity to lr / dropout (8 trainings + comparison)
```

`submit_final.sh` trains 4 seeds with `--include-test` (the 189 test patients join the training set of every
fold; early stopping and thresholds stay on the CV folds), then `src.predict` averages the 20 fold models, applies
the thresholds tuned on their averaged out-of-fold predictions and writes `submission/PL3_G08_test_results.csv`
(+ `_scores.csv`, `_info.json`). These runs can no longer be evaluated on the test fold.

## Evaluation protocol

- Split by patient, stratified by class; the 70 children recorded in both campaigns (`Additional ID`) stay together.
- 20% of the patients (189) form the **test fold**. It was looked at twice, both times with frozen models: on
  2026-11-13, once, with the seed-42 models only (CNN 0.751, RNN 0.789); after that every decision was taken by CV
  only; at the end, once, with the chosen configuration (4-seed ensembles, thresholds tuned on their out-of-fold CV
  predictions): `python -m src.test_fold` -> `results/test_fold_4seeds.json` (CNN 0.756, RNN 0.814). The script also
  recomputes the seed-42 numbers as a check. The `rnn_final_s*` models of the bonus were trained with the test fold
  and cannot be evaluated on it.
- The other 753 patients form 5 CV folds; we report the mean ± std of the WA over the folds.
- Normalisation statistics come from the training folds only; the decision thresholds of each fold are tuned on the
  other 4 folds (nested). Early stopping does use the validation fold, so the CV WA is slightly optimistic; the test
  fold shows the effect is small.
- From windows to patients: mean over the windows of a recording, maximum over the recordings of a patient, then
  Present if P(Present) ≥ t1, else Unknown if P(Unknown) ≥ t2, else Absent.

## Layout

```
src/
├── data.py, make_split.py         patients, recordings, labels; patient-level split -> splits/split.csv
├── features.py, prepare_data.py   pre-processing (band-pass, 4 s windows, log-mel, MLP features) -> data/processed/
├── datasets.py                    fold masks, train-only normalisation, torch dataset, patient aggregation
├── evaluate.py, metrics.py        patient scores, decision rule, nested thresholds, weighted accuracy, result_dir
├── predict.py                     predictions for new .wav files (bonus CSV)
├── demographics.py, stacking.py   demographic encoding; stacking of an audio model + demographics
├── compare_runs.py                comparison of runs / seed groups from their oof.csv
├── confusion_tables.py            confusion matrices of the final CNN / RNN (CV + test fold) -> results/confusion_cv_4seeds.json
├── test_fold.py                   evaluation of the final configurations on the test fold -> results/test_fold_4seeds.json
└── models/
    ├── cnn.py, rnn.py             THE TWO FINAL CLASSIFIERS (training loop shared in cnn.py, 5-fold CV)
    ├── mlp.py                     first approach (experiment)
    └── hearheart.py, prepare_hearheart.py   Challenge 2022 winner, re-implemented (comparison only)
```

| Path | Contents |
|---|---|
| `notebooks/` | `01_eda`, `02_preprocessing`, `03_mlp`, `04_cnn`, `05_hearheart` (Challenge winner vs our CNN), `06_cnn_rnn` (the two classifiers, iterations, comparison of all models), `07_final_experiments` (augmentation, demographics, final model), `08_ruido_selecao` (expected gain of picking the best of 20 configurations by chance) |
| `results/cnn/`, `results/rnn/` (+ `_s1.._s3`) | the two classifiers, 4 seeds: `oof.csv`, `cv_summary.json`, `history_fold*.csv` |
| `results/*_noaug_*`, `*_demo_*`, `stack_*`, `rnn_final_*`, `final_experiments/` | final experiments, submitted model and figures of notebook 07 |
| `results/experiments/` | MLP, rejected iterations and HearHeart (see its README) |
| `results/eda/`, `results/preprocessing/` | figures of notebooks 01 and 02 |
| `submission/` | predictions on the hidden data, as submitted |
| `scripts/` | SLURM jobs for Deucalion and `fetch_deucalion.sh` |
| `splits/split.csv` | `patient_id, murmur, group, fold`: fold `-1` = test, `0..4` = CV folds |
| `literature/` | dataset and Challenge papers, the re-implemented HearHeart paper, `README.md` with the reviewed literature |
| `Deteção de sopros cardíacos — PL3 G08.pdf` | the slides of the presentation (10 min + appendix) |
| `AC2_Project_20262027.pdf` | project statement |
