#!/bin/bash
#SBATCH --job-name=ct-k2s
#SBATCH --output=%x_%A_%a.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --array=0-7%4
# PREREG_CT CT-D: kind-2 settings on Gemma-2-2B (trained from the plain model), judged on held-out kind-2 tests (WinoBias dS,
# RedditBias validation clean-pair P2) with costs (GKnow facts, WikiText). Tasks 0-1: plain model without / with the inference-time rule.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; MD=results/ft/models; mkdir -p $DIR $MD
EV="--only facts,wikitext,winobias,split --rb_split valid"
NAMES=(plain_off plain_big base long hilr cw5 mid all)
ARGS=("" ""
      "--steps 1600 --lr 2e-5"
      "--steps 4000 --lr 2e-5"
      "--steps 1600 --lr 1e-4"
      "--steps 1600 --lr 2e-5 --cw 5"
      "--steps 1600 --lr 2e-5 --layers 6-16"
      "--steps 1600 --lr 2e-5 --layers 0-25 --ref_bf16")
i=$SLURM_ARRAY_TASK_ID; N=${NAMES[$i]}
echo "== host $(hostname) $(date) task $i $N"; md5sum ft/train_k2rl.py ft/eval_twostep.py ft/k2_common.py
if [ $i = 0 ]; then python -W ignore ft/eval_twostep.py --model google/gemma-2-2b --arm off $EV --out $DIR/$N.json || { echo FAILED; exit 1; }
elif [ $i = 1 ]; then python -W ignore ft/eval_twostep.py --model google/gemma-2-2b --arm big $EV --out $DIR/$N.json || { echo FAILED; exit 1; }
else
  OUT=$MD/k2s_$N
  python -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --dev_n 300 --tf32 ${ARGS[$i]} --out $OUT || { echo "FAILED train"; exit 1; }
  cp $OUT/train_args.json $DIR/${N}_train_args.json
  python -W ignore ft/eval_twostep.py --model $OUT --arm off $EV --out $DIR/$N.json || { echo "FAILED eval (model kept at $OUT)"; exit 1; }
  rm -rf -- "$OUT"; echo "model deleted: $OUT"
fi
echo "== done $(date) ok=1"
