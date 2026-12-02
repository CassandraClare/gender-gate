#!/bin/bash
#SBATCH --job-name=ft-sep
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_FT sections 41 and 41b. Smoke on Pythia-160m (100 words) first; stops on any failure.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"
python -W ignore ft/separability.py --model EleutherAI/pythia-160m --out results/sep_smoke --limit 100 || { echo "FAILED smoke"; exit 1; }
python -W ignore ft/gate_words.py --out results/sep || { echo "FAILED gate_words"; exit 1; }
for M in EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B allenai/OLMo-2-1124-7B; do
  python -W ignore ft/separability.py --model $M --out results/sep --bs 32 || echo "FAILED $M"
done
echo "== done $(date)"
