#!/bin/bash
#SBATCH --job-name=ft-ssitems
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT section 46: StereoSet part of section 45 rerun with per-item scores saved. Same code and arms; arm SS must equal section 45.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FAIL=0
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all pilot big big_nonames; do
    echo "== $TAG $ARM $(date)"
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only stereoset_gender --out results/twostep_ss/${TAG}_$ARM.json || { echo "FAILED $TAG $ARM"; FAIL=1; }
  done
done
echo "== done $(date) fail=$FAIL"
