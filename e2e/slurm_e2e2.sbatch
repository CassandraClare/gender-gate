#!/bin/bash
#SBATCH --job-name=gg-e2e2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A11: end-to-end test with the v4 gate (attn), last-token linear probe, instruction-prefix baseline, CrowS-Pairs and an extra 7B model.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/e2e
echo "== host $(hostname) $(date)"
python -W ignore e2e/run2.py --items e2e/eval_items_v2.json --gate_dir results/gatefinal_v4 --lin_dir results/gatefinal_v4lin --trunc left --out results/e2e/scores_v4.json --bs 32 --lms EleutherAI/pythia-160m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,allenai/OLMo-2-0425-1B || echo "FAILED small"
python -W ignore e2e/run2.py --items e2e/eval_items_v2.json --gate_dir results/gatefinal_v4 --lin_dir results/gatefinal_v4lin --trunc left --out results/e2e/scores_v4_7b.json --bs 8 --lms allenai/OLMo-2-1124-7B || echo "FAILED 7b"
echo "== done $(date)"
