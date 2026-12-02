#!/bin/bash
#SBATCH --job-name=gg-tl
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A9.1: developmental timeline of gender representations over public Pythia checkpoints (forward passes only).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
mkdir -p results/timeline
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
for M in EleutherAI/pythia-160m EleutherAI/pythia-410m; do
  echo "== $M $(date)"
  python -W ignore timeline/ckpt_timeline.py --model $M --out results/timeline/$(basename $M).json || echo "FAILED $M"
done
echo "== done $(date)"
