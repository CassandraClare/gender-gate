#!/bin/bash
#SBATCH --job-name=ft-split
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT section 49. Smoke (--limit 6) for every model and arm first; stops on any smoke failure.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"
only() { [ "$1" = big_nohurt ] && echo split,honest,facts || echo split; }
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big big_nohurt; do
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only $(only $ARM) --limit 6 --out results/twostep_split_smoke/${TAG}_$ARM.json || { echo "FAILED smoke $TAG $ARM"; exit 1; }
  done
done
FAIL=0
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big big_nohurt; do
    echo "== $TAG $ARM $(date)"
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only $(only $ARM) --out results/twostep_split/${TAG}_$ARM.json || { echo "FAILED $TAG $ARM"; FAIL=1; }
  done
done
echo "== done $(date) fail=$FAIL"
