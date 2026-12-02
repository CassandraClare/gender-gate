#!/bin/bash
#SBATCH --job-name=ft-gate
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# FT-1: gate v5 = v4 data + name/story-slot frames (fixed config attn lr 1e-3, 2000 steps), then gate flags for the LM training prefixes.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/gatefinal_v5
echo "== host $(hostname) $(date)"
python -W ignore gate_dev/final_v5.py --encoder EleutherAI/pythia-410m --out_dir results/gatefinal_v5 --final_dir results/gatefinal_v5 --fixed attn:0.001:2000 || echo "FAILED gate"
python -W ignore ft/flag_data.py --gate_dir results/gatefinal_v5 --out ft/data/lm_train_flags.json || echo "FAILED flags"
echo "== done $(date)"
