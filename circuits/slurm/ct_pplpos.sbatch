#!/bin/bash
#SBATCH --job-name=ct-ppl
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-D note: WikiText perplexity of the plain model by position in the window (baseline for the trained settings).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum ft/eval_twostep.py; echo "== host $(hostname) $(date)"
python -W ignore ft/eval_twostep.py --model google/gemma-2-2b --arm off --only wikitext --out results/ct_k2sweep/plain_ppl.json || { echo FAILED; exit 1; }
echo "== done $(date) ok=1"
