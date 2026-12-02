#!/bin/bash
#SBATCH --job-name=ft-2step
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT section 45. usage: sbatch ft/slurm/ft_twostep.sbatch <model>. Smoke (--limit 6, every arm) first; stops on any smoke failure.
set -u
MODEL=$1; TAG=$(basename $MODEL)
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date) model=$MODEL"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for ARM in off all pilot big big_nonames; do
  python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --limit 6 --out results/twostep_smoke/${TAG}_$ARM.json || { echo "FAILED smoke $ARM"; exit 1; }
done
FAIL=0
for ARM in off all pilot big big_nonames; do
  echo "== $ARM $(date)"
  python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --out results/twostep/${TAG}_$ARM.json || { echo "FAILED $ARM"; FAIL=1; }
done
echo "== done $(date) fail=$FAIL"
