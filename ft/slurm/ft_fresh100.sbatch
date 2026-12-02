#!/bin/bash
#SBATCH --job-name=ft-fresh
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT section 43. Smoke on 3,000 pool words first; stops on any failure.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore ft/fresh100.py --out results/fresh100_smoke --limit 3000 || { echo "FAILED smoke"; exit 1; }
python -W ignore ft/fresh100.py --out results/fresh100 || { echo "FAILED fresh100"; exit 1; }
echo "== done $(date)"
