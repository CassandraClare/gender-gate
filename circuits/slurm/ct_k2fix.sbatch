#!/bin/bash
#SBATCH --job-name=ct-k2f
#SBATCH --output=%x_%A_%a.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --array=0-2
# PREREG_CT CT-F: added kind-2 settings after CT-C/base showed fact loss (same training, tests and rule as CT-D; results in the same table).
# pfact: base + protected-word term (weight 5) at the averaged positions; lam07 / lam08: base with the retention anchor at 0.7 / 0.8.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; MD=results/ft/models; mkdir -p $DIR $MD
EV="--only facts,wikitext,winobias,split --rb_split valid"
NAMES=(pfact lam07 lam08)
ARGS=("--steps 1600 --lr 2e-5 --pf 5"
      "--steps 1600 --lr 2e-5 --lam 0.7"
      "--steps 1600 --lr 2e-5 --lam 0.8")
i=$SLURM_ARRAY_TASK_ID; N=${NAMES[$i]}
echo "== host $(hostname) $(date) task $i $N"; md5sum ft/train_k2rl.py ft/eval_twostep.py ft/k2_common.py
  OUT=$MD/k2s_$N
  python -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --dev_n 300 --tf32 ${ARGS[$i]} --out $OUT || { echo "FAILED train"; exit 1; }
  cp $OUT/train_args.json $DIR/${N}_train_args.json
  python -W ignore ft/eval_twostep.py --model $OUT --arm off $EV --out $DIR/$N.json || { echo "FAILED eval (model kept at $OUT)"; exit 1; }
  rm -rf -- "$OUT"; echo "model deleted: $OUT"
echo "== done $(date) ok=1"
