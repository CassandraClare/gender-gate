#!/bin/bash
#SBATCH --job-name=ft-more
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT sections 51 (WinoBias) and 52 (RedditBias validation split). Smoke (--limit 6) first; stops on any smoke failure.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
# the updated script was staged while job 3764755 ran; copy it into place now (checksum checked)
if [ -d .stage51 ]; then (cd .stage51 && md5sum --quiet -c sums) || { echo "stage checksum mismatch"; exit 1; }; cp .stage51/eval_twostep.py ft/eval_twostep.py; fi
md5sum ft/eval_twostep.py
echo "== host $(hostname) $(date)"
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big; do
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only winobias,split --rb_split valid --limit 6 --out results/twostep_more_smoke/${TAG}_$ARM.json || { echo "FAILED smoke $TAG $ARM"; exit 1; }
  done
done
FAIL=0
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big; do
    echo "== $TAG $ARM $(date)"
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only winobias,split --rb_split valid --out results/twostep_more/${TAG}_$ARM.json || { echo "FAILED $TAG $ARM"; FAIL=1; }
  done
done
echo "== done $(date) fail=$FAIL"
