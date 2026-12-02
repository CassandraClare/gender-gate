#!/bin/bash
#SBATCH --job-name=ft-judge2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
# PREREG_FT section 39: train and score judge v2. SMOKE=1: 4,000 gate rows, 60 steps (checkpoint every 30), one seed.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date) smoke=${SMOKE:-0}"
if [ "${SMOKE:-0}" = 1 ]; then
  python -W ignore ft/train_judge_v2.py --out_dir results/judge_v2_smoke --limit 4000 --steps 60 --every 30 --seeds 0 || { echo "FAILED judge2 smoke"; exit 1; }
else
  python -W ignore ft/train_judge_v2.py --out_dir results/judge_v2 || { echo "FAILED judge2"; exit 1; }
fi
echo "== done $(date)"
