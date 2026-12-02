#!/bin/bash
#SBATCH --job-name=gg-gen
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A11.7: generation sanity check with the v4 gate on OLMo-2-1B.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/gen
python -W ignore e2e/gen_check.py --lm allenai/OLMo-2-0425-1B --gate_dir results/gatefinal_v4 --n 100 --reps 4 --steps 20 --out results/gen/gen_olmo1b.json || echo FAILED
echo "== done $(date)"
