#!/bin/bash
#SBATCH --job-name=ft-swapchk
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
# PREREG_FT section 48. Smoke (--limit 3) first, then full, both models.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"
FAIL=0
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  python -W ignore ft/swap_check.py --model $MODEL --limit 3 --out results/swap_check_smoke/$TAG.json || { echo "FAILED smoke $TAG"; exit 1; }
  python -W ignore ft/swap_check.py --model $MODEL --out results/swap_check/$TAG.json || { echo "FAILED $TAG"; FAIL=1; }
done
echo "== done $(date) fail=$FAIL"
