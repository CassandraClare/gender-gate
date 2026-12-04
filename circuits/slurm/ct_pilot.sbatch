#!/bin/bash
#SBATCH --job-name=ct-pilot
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT.md pilot: Gemma-2-2B + GemmaScope transcoders. Smoke first, then the full run.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
source .ct_env/bin/activate
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/items.json circuits/run_pilot.py
echo "== host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -W ignore circuits/run_pilot.py --out results/ct_pilot_smoke --smoke --save_graphs 0 || { echo "FAILED smoke"; exit 1; }
python -W ignore circuits/run_pilot.py --out results/ct_pilot || { echo "FAILED full"; exit 1; }
echo "== done $(date) ok=1"
