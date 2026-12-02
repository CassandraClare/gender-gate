#!/bin/bash
#SBATCH --job-name=gg-ood
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A11.5: out-of-distribution natural slots (CNN/DailyMail) with the v4 gate.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"
python -W ignore e2e/run2.py --items e2e/eval_items_ood.json --gate_dir results/gatefinal_v4 --trunc left --out results/e2e/scores_ood.json --bs 32 --crows /nonexistent --lms EleutherAI/pythia-160m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,allenai/OLMo-2-0425-1B || echo FAILED
echo "== done $(date)"
