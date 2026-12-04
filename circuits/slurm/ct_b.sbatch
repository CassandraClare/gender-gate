#!/bin/bash
#SBATCH --job-name=ct-b
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT.md follow-up CT-B. Smoke first, then the full run.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
source .ct_env/bin/activate
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/items.json circuits/run_ctb.py circuits/score_ctb.py
echo "== host $(hostname) $(date)"
python -W ignore circuits/run_ctb.py --out results/ct_b_smoke --smoke || { echo "FAILED smoke"; exit 1; }
python -W ignore circuits/run_ctb.py --out results/ct_b || { echo "FAILED full"; exit 1; }
echo "== done $(date) ok=1"
