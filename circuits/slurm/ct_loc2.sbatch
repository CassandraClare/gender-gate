#!/bin/bash
#SBATCH --job-name=ct-loc2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-H: 2 x 2 routing test (stereotype / fact x content word / pronoun), attention and MLP swaps on plain Gemma-2-2B. No training.
set -u
cd "$HOME/gender-gate"
CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/locate_k2b.py; echo "== host $(hostname) $(date)"
$CT -W ignore circuits/locate_k2b.py --out results/ct_loc2_smoke --smoke || { echo "FAILED smoke"; exit 1; }
$CT -W ignore circuits/locate_k2b.py --out results/ct_loc2 || { echo "FAILED"; exit 1; }
echo "== done $(date) ok=1"
