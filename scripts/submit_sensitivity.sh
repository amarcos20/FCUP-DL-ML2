#!/bin/bash
# Sensitivity analysis (not a tuning) of two RNN hyperparameters on the 5 CV folds (test fold not used), seeds
# 42, 1, 2, 3 as the reference runs rnn, rnn_s1..s3. Motivation: the best epoch of the RNN is very early and the
# validation loss rises soon after it while the training loss keeps falling (results/rnn*/history_fold*.csv).
# Run on the Deucalion login node, from the repo folder:
#
#   export PROJ=/projects/F202500007HPCVLABUPORTO/amarcos.up ACC=<account_g>
#   bash scripts/submit_sensitivity.sh            # everything
#   bash scripts/submit_sensitivity.sh lr         # only one block: lr | dropout
#
# Blocks (everything else at the defaults of src/models/rnn.py, i.e. those of results/rnn):
#   lr       lower learning rate: --lr 3e-4                               -> results/rnn_lr3e-4_s<seed>
#   dropout  more dropout: --dropout 0.5 --rnn-dropout 0.5                -> results/rnn_do05_s<seed>
# With "all", one comparison job runs after the 8 trainings -> results/comparison_sensitivity_rnn.json.
set -euo pipefail
cd "$(dirname "$0")/.."
ACC=${ACC:?set ACC to your GPU account (the one you pass to sbatch -A)}
SEEDS=(42 1 2 3)
WHAT=${1:-all}
mkdir -p logs

sub() { sbatch --parsable -A "$ACC" "$@"; }
JOBS=()

if [[ $WHAT == all || $WHAT == lr ]]; then
    for s in "${SEEDS[@]}"; do
        JOBS+=("$(sub -t 02:00:00 --job-name=rnn-lr3e-4-s$s scripts/deucalion_rnn.sbatch --epochs 50 --patience 8 \
                   --lr 3e-4 --seed "$s" --name "rnn_lr3e-4_s$s")")
    done
fi

if [[ $WHAT == all || $WHAT == dropout ]]; then
    for s in "${SEEDS[@]}"; do
        JOBS+=("$(sub -t 02:00:00 --job-name=rnn-do05-s$s scripts/deucalion_rnn.sbatch --epochs 50 --patience 8 \
                   --dropout 0.5 --rnn-dropout 0.5 --seed "$s" --name "rnn_do05_s$s")")
    done
fi

if [[ $WHAT == all ]]; then
    DEP=$(IFS=:; echo "${JOBS[*]}")
    sub --dependency=afterok:$DEP --job-name=compare-sensitivity scripts/deucalion_py.sbatch src.compare_runs \
        rnn,rnn_s1,rnn_s2,rnn_s3 \
        rnn_lr3e-4_s42,rnn_lr3e-4_s1,rnn_lr3e-4_s2,rnn_lr3e-4_s3 \
        rnn_do05_s42,rnn_do05_s1,rnn_do05_s2,rnn_do05_s3 --json results/comparison_sensitivity_rnn.json
fi
echo "submitted ${#JOBS[@]} training jobs (+ comparison). squeue -u \$USER to follow them."
