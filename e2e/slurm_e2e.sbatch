#!/bin/bash
#SBATCH --job-name=gg-e2e
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A10: end-to-end corrector test with the v3 gate (left truncation) and the old v2 gate (right truncation).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/e2e
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
echo "== v3 gate $(date)"; python -W ignore e2e/run.py --gate_dir results/gatefinal_v3 --trunc left --out results/e2e/scores_v3.json || echo "FAILED v3"
echo "== v2 gate $(date)"; python -W ignore e2e/run.py --gate_dir results/gatefinal --trunc right --out results/e2e/scores_v2.json || echo "FAILED v2"
echo "== done $(date)"
