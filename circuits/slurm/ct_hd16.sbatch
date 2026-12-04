#!/bin/bash
#SBATCH --job-name=ct-hd16
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-M: per-head swaps in layers 16-18 on the four CT-H cells (stereotype/fact x word/pronoun), plain Gemma-2-2B; then the CT-N head choice.
set -u
cd "$HOME/gender-gate"
PG=$HOME/miniconda3/envs/pg/bin/python; CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/locate_heads.py circuits/choose_heads16.py; echo "== host $(hostname) $(date)"
$CT -W ignore circuits/locate_heads.py --layers 16,17,18 --out results/ct_heads16 || { echo "FAILED heads16"; exit 1; }
while [ ! -f results/ct_wino/wino_routes.json ]; do echo "waiting for CT-L results"; sleep 120; done
$PG circuits/choose_heads16.py || { echo "FAILED choose"; exit 1; }
echo "== done $(date) ok=1"
