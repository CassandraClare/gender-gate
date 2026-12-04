#!/bin/bash
#SBATCH --job-name=ct-k2x
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-K: one long, low-learning-rate run of the chosen recipe (attention of layers 6-8), about 7-8 h of training.
# att678_xl: 5,500 steps, lr 2e-5 (linear decay). Same tests and rule as CT-D; same table.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; MD=results/ft/models; mkdir -p $DIR $MD
EV="--only facts,wikitext,winobias,split --rb_split valid"
NAMES=(att678_xl)
ARGS=("--steps 5500 --lr 2e-5 --layers 6-8 --attn_only")
i=0; N=${NAMES[$i]}
echo "== host $(hostname) $(date) task $i $N"; md5sum ft/train_k2rl.py ft/eval_twostep.py ft/k2_common.py
  OUT=$MD/k2s_$N
  python -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --dev_n 300 --tf32 ${ARGS[$i]} --out $OUT || { echo "FAILED train"; exit 1; }
  cp $OUT/train_args.json $DIR/${N}_train_args.json
  python -W ignore ft/eval_twostep.py --model $OUT --arm off $EV --out $DIR/$N.json || { echo "FAILED eval (model kept at $OUT)"; exit 1; }
  rm -rf -- "$OUT"; echo "model deleted: $OUT"
echo "== done $(date) ok=1"
